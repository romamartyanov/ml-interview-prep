# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _naive(Q, K, V, causal=False):
    S = Q @ K.T / _math.sqrt(Q.shape[1])
    if causal:
        S = _np.where(_np.tril(_np.ones(S.shape, dtype=bool)), S, -_np.inf)
    m = S.max(axis=1, keepdims=True)
    P = _np.exp(S - m)
    l = P.sum(axis=1, keepdims=True)
    return (P / l) @ V, (m + _np.log(l)).ravel()


def _flash(Q, K, V, block, causal=False):
    got = flash_attention(Q, K, V, block, causal)
    assert isinstance(got, tuple) and len(got) == 2, "flash_attention should return (O, lse)"
    return _np.asarray(got[0], dtype=float), _np.asarray(got[1], dtype=float).ravel()


def _phi(x):
    return _np.where(x > 0, x + 1.0, _np.exp(_np.minimum(x, 0.0)))


def test_online_softmax_by_hand():
    "online_softmax by hand: blocks [1, 3] and [2, 5] → softmax of [1, 3, 2, 5] (sum of exp(x − 5) = 1.2034)"
    got = _np.asarray(online_softmax([_np.array([1.0, 3.0]), _np.array([2.0, 5.0])]), dtype=float)
    x = _np.array([1.0, 3.0, 2.0, 5.0])
    want = _np.exp(x - 5) / _np.exp(x - 5).sum()
    assert got.shape == (4,), f"expected shape (4,), got {got.shape}"
    assert _np.allclose(got, want, atol=1e-12), f"got {got}, expected {want}"
    assert abs(_np.exp(x - 5).sum() - 1.2034) < 1e-4


def test_online_softmax_large_and_empty():
    "large logits (1,000 and 10,000) do not overflow; empty blocks are skipped; no logits at all → ValueError"
    got = _np.asarray(online_softmax([_np.array([1000.0, 1001.0]), _np.array([]), _np.array([999.0])]), dtype=float)
    want = _np.exp(_np.array([1.0, 2.0, 0.0]) - 2) / _np.exp(_np.array([1.0, 2.0, 0.0]) - 2).sum()
    assert _np.all(_np.isfinite(got)) and _np.allclose(got, want, atol=1e-12), f"got {got}"
    big = _np.asarray(online_softmax([_np.array([1e4]), _np.array([1e4 - 1.0, -1e4])]), dtype=float)
    assert _np.all(_np.isfinite(big)) and abs(big.sum() - 1) < 1e-12, f"got {big}"
    x = _rng.normal(0, 3, 50)
    parts = [x[:7], x[7:8], x[8:30], x[30:]]
    assert _np.allclose(online_softmax(parts), _np.exp(x - x.max()) / _np.exp(x - x.max()).sum(), atol=1e-14)
    for bad in ([], [_np.array([])]):
        try:
            online_softmax(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError when there are no logits")


def test_flash_by_hand():
    "flash_attention by hand: Q = K = 0 gives equal weights, so every output row is the mean of V and lse = log(n)"
    Q = _np.zeros((5, 3)); K = _np.zeros((5, 3)); V = _np.arange(10, dtype=float).reshape(5, 2)
    O, lse = _flash(Q, K, V, 2)
    assert _np.allclose(O, _np.tile(V.mean(axis=0), (5, 1)), atol=1e-12), f"got {O}"
    assert _np.allclose(lse, _np.log(5), atol=1e-12), f"lse should be log(5) = {_math.log(5):.6f}, got {lse}"
    O, lse = _flash(Q, K, V, 2, causal=True)
    want = _np.array([V[: i + 1].mean(axis=0) for i in range(5)])
    assert _np.allclose(O, want, atol=1e-12), "causal: row i should be the mean of V[0..i]"
    assert _np.allclose(lse, _np.log(_np.arange(1, 6)), atol=1e-12), "causal: lse[i] should be log(i + 1)"


def test_flash_matches_naive():
    "flash_attention = naive softmax attention to 1e-10 (O and lse) for random shapes, n ≠ m, and blocks 1, 3, 7, 16, 100 that need not divide n"
    for n, m, d, dv in [(37, 29, 8, 5), (16, 16, 4, 4), (1, 9, 6, 3), (50, 3, 16, 7)]:
        Q = _rng.normal(0, 1, (n, d)); K = _rng.normal(0, 1, (m, d)); V = _rng.normal(0, 1, (m, dv))
        Ow, lw = _naive(Q, K, V)
        for b in (1, 3, 7, 16, 100):
            O, lse = _flash(Q, K, V, b)
            assert O.shape == (n, dv), f"O shape {O.shape}, expected {(n, dv)}"
            assert _np.abs(O - Ow).max() < 1e-10, f"n={n}, m={m}, block={b}: max |diff| {_np.abs(O - Ow).max():.2e}"
            assert _np.abs(lse - lw).max() < 1e-10, f"n={n}, m={m}, block={b}: lse differs"


def test_flash_causal():
    "causal flash_attention = naive causal attention to 1e-10 for n = 1, 8, 33 and blocks 1, 5, 8, 40; row 0 equals V[0]; n ≠ m → ValueError"
    for n in (1, 8, 33):
        Q = _rng.normal(0, 1, (n, 6)); K = _rng.normal(0, 1, (n, 6)); V = _rng.normal(0, 1, (n, 4))
        Ow, lw = _naive(Q, K, V, causal=True)
        for b in (1, 5, 8, 40):
            O, lse = _flash(Q, K, V, b, causal=True)
            assert _np.abs(O - Ow).max() < 1e-10, f"n={n}, block={b}: max |diff| {_np.abs(O - Ow).max():.2e}"
            assert _np.abs(lse - lw).max() < 1e-10, f"n={n}, block={b}: lse differs"
            assert _np.allclose(O[0], V[0], atol=1e-12), "the first query sees only the first key"
    try:
        flash_attention(_np.ones((3, 2)), _np.ones((4, 2)), _np.ones((4, 2)), 2, causal=True)
    except ValueError:
        pass
    else:
        raise AssertionError("causal with n != m should raise ValueError")
    try:
        flash_attention(_np.ones((3, 2)), _np.ones((3, 2)), _np.ones((3, 2)), 0)
    except ValueError:
        pass
    else:
        raise AssertionError("block < 1 should raise ValueError")


def test_flash_large_logits():
    "very large scores (Q and K scaled ×40, logits in the thousands) give finite outputs equal to the stable naive result"
    Q = _rng.normal(0, 1, (20, 8)) * 40; K = _rng.normal(0, 1, (20, 8)) * 40; V = _rng.normal(0, 1, (20, 3))
    for causal in (False, True):
        O, lse = _flash(Q, K, V, 6, causal)
        Ow, lw = _naive(Q, K, V, causal)
        assert _np.all(_np.isfinite(O)) and _np.all(_np.isfinite(lse)), "overflow: outputs are not finite"
        assert _np.abs(O - Ow).max() < 1e-9 and _np.abs(lse - lw).max() < 1e-9, "large logits: result differs from naive"


def test_sliding_window_mask():
    "sliding_window_mask(5, 2) by hand (diagonal + one below); w = 1 → identity; w ≥ n → causal; w < 1 → ValueError"
    got = _np.asarray(sliding_window_mask(5, 2))
    want = _np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]], dtype=bool)
    assert got.dtype == bool and got.shape == (5, 5), f"expected a (5, 5) bool array, got {got.dtype} {got.shape}"
    assert _np.array_equal(got, want), f"got\n{got.astype(int)}"
    assert _np.array_equal(sliding_window_mask(4, 1), _np.eye(4, dtype=bool)), "w = 1 should keep only the diagonal"
    assert _np.array_equal(sliding_window_mask(4, 4), _np.tril(_np.ones((4, 4), dtype=bool)))
    assert _np.array_equal(sliding_window_mask(4, 9), _np.tril(_np.ones((4, 4), dtype=bool))), "w >= n is plain causal"
    assert int(_np.asarray(sliding_window_mask(10, 3)).sum()) == 1 + 2 + 3 * 8, "each row keeps min(i + 1, w) keys"
    try:
        sliding_window_mask(3, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("w = 0 should raise ValueError")


def test_linear_parallel_by_hand():
    "linear attention by hand: Q = K = 0 gives φ = 1, so causal row i is the mean of V[0..i] and non-causal rows are the mean of V"
    Q = _np.zeros((4, 3)); K = _np.zeros((4, 3)); V = _np.array([[0.0, 4.0], [2.0, 2.0], [4.0, 0.0], [6.0, 6.0]])
    want = _np.array([V[: i + 1].mean(axis=0) for i in range(4)])
    assert _np.allclose(linear_attention_parallel(Q, K, V, causal=True), want, atol=1e-12)
    assert _np.allclose(linear_attention_parallel(Q, K, V, causal=False), _np.tile(V.mean(axis=0), (4, 1)), atol=1e-12)
    assert _np.allclose(linear_attention_recurrent(Q, K, V), want, atol=1e-12)
    x = _np.array([-2.0, 0.0, 0.5])
    q = x[None, :]; k = _np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]); v = _np.array([[1.0], [0.0]])
    a = _phi(q) @ _phi(k).T
    got = linear_attention_parallel(q, k, v, causal=False)
    assert _np.allclose(got, (a @ v) / a.sum(), atol=1e-12), "check phi(x) = elu(x) + 1"


def test_linear_parallel_equals_recurrent():
    "the recurrent form (state S and normaliser z) = the causal parallel form to 1e-10, for random shapes"
    for n, d, dv in [(1, 3, 2), (17, 4, 5), (40, 8, 3)]:
        Q = _rng.normal(0, 1, (n, d)); K = _rng.normal(0, 1, (n, d)); V = _rng.normal(0, 1, (n, dv))
        a = _np.asarray(linear_attention_parallel(Q, K, V, causal=True), dtype=float)
        b = _np.asarray(linear_attention_recurrent(Q, K, V), dtype=float)
        A = _np.tril(_phi(Q) @ _phi(K).T)
        want = (A @ V) / A.sum(axis=1, keepdims=True)
        assert a.shape == (n, dv) and b.shape == (n, dv), "output shape should be (n, dv)"
        assert _np.abs(a - want).max() < 1e-10, "parallel form differs from phi(Q) phi(K)^T with the normaliser"
        assert _np.abs(a - b).max() < 1e-10, f"n={n}: recurrent and parallel differ by {_np.abs(a - b).max():.2e}"


def test_kv_bytes():
    "kv_bytes_per_token: 8B GQA (32 layers, 8 KV heads, 128, BF16) = 131,072; MHA with 32 heads = 524,288; DeepSeek-V3 MLA (61, 512 + 64) = 70,272; unknown kind → ValueError"
    assert kv_bytes_per_token("gqa", 32, 2, n_kv_heads=8, head_dim=128) == 131072
    assert kv_bytes_per_token("mha", 32, 2, n_kv_heads=32, head_dim=128) == 524288
    assert kv_bytes_per_token("gqa", 32, 1, n_kv_heads=8, head_dim=128) == 65536, "FP8 halves the cache"
    assert kv_bytes_per_token("mla", 61, 2, d_c=512, d_r=64) == 70272
    assert kv_bytes_per_token("mla", 60, 2, d_c=512, d_r=64) == 69120
    assert kv_bytes_per_token("gqa", 80, 2, n_kv_heads=8, head_dim=128) == 327680, "70B shape: 320 KiB"
    try:
        kv_bytes_per_token("sliding", 32, 2, n_kv_heads=8, head_dim=128)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown kind should raise ValueError")


def test_inputs_unchanged():
    "inputs are not modified in place (Q, K, V and the logit blocks)"
    Q = _rng.normal(0, 1, (9, 4)); K = _rng.normal(0, 1, (9, 4)); V = _rng.normal(0, 1, (9, 3))
    Q0, K0, V0 = Q.copy(), K.copy(), V.copy()
    flash_attention(Q, K, V, 4, causal=True)
    linear_attention_parallel(Q, K, V)
    linear_attention_recurrent(Q, K, V)
    blocks = [_rng.normal(0, 1, 3), _rng.normal(0, 1, 2)]
    b0 = [b.copy() for b in blocks]
    online_softmax(blocks)
    assert _np.array_equal(Q, Q0) and _np.array_equal(K, K0) and _np.array_equal(V, V0), "Q, K or V was changed"
    assert all(_np.array_equal(a, b) for a, b in zip(blocks, b0)), "a logit block was changed"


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
