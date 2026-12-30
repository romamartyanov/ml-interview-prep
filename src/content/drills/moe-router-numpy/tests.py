# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)
_L2, _L4 = _math.log(2), _math.log(4)


def _route(logits, k, renorm=True):
    got = topk_route(_np.array(logits, dtype=float), k, renorm)
    assert isinstance(got, tuple) and len(got) == 2, "topk_route should return (idx, weights)"
    idx, w = _np.asarray(got[0]), _np.asarray(got[1], dtype=float)
    return idx, w


def _soft(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = _np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _experts(n, d, h):
    return [(_rng.normal(0, 1, (d, h)), _rng.normal(0, 1, (h, d))) for _ in range(n)]


def _dense_loop(x, W_r, experts, k, renorm):
    # reference: every token, every chosen expert, one at a time
    p = _soft(x @ W_r)
    y = _np.zeros_like(x)
    for t in range(len(x)):
        order = sorted(range(p.shape[1]), key=lambda i: (-p[t, i], i))[:k]
        g = p[t, order]
        if renorm:
            g = g / g.sum()
        for gi, e in zip(g, order):
            W1, W2 = experts[e]
            y[t] += gi * (_np.maximum(x[t] @ W1, 0) @ W2)
    return y


def test_topk_by_hand():
    "topk_route by hand: logits [0, ln2, ln4] → probs 1/7, 2/7, 4/7; top-2 = experts [2, 1] with weights [2/3, 1/3]"
    idx, w = _route([[0.0, _L2, _L4]], 2)
    assert idx.shape == (1, 2) and w.shape == (1, 2), f"shapes {idx.shape}, {w.shape}: expected (1, 2) each"
    assert idx.tolist() == [[2, 1]], f"idx {idx.tolist()}: expected [[2, 1]] (largest first)"
    _np.testing.assert_allclose(w, [[2 / 3, 1 / 3]], rtol=1e-12)


def test_topk_no_renorm():
    "renorm=False keeps the full-softmax probabilities (4/7, 2/7, sum 6/7 < 1); renorm=True = softmax over the chosen logits only"
    idx, w = _route([[0.0, _L2, _L4]], 2, renorm=False)
    _np.testing.assert_allclose(w, [[4 / 7, 2 / 7]], rtol=1e-12)
    z = _rng.normal(0, 2, (20, 8))
    idx, w = _route(z, 3, renorm=True)
    want = _soft(_np.take_along_axis(z, idx, axis=1))
    _np.testing.assert_allclose(w, want, rtol=1e-10, err_msg="softmax over all + top-k + renormalise must equal top-k + softmax over the k logits")


def test_topk_order_ties():
    "top-k is sorted largest first; ties go to the lower expert index ([1, 1, 1, 0] top-2 → [0, 1]); 1 <= k <= N else ValueError"
    idx, w = _route([[1.0, 1, 1, 0], [0.0, 3, 3, 3]], 2)
    assert idx.tolist() == [[0, 1], [1, 2]], f"idx {idx.tolist()}: expected [[0, 1], [1, 2]]"
    _np.testing.assert_allclose(w, [[0.5, 0.5], [0.5, 0.5]], rtol=1e-12)
    z = _rng.normal(0, 1, (30, 6))
    idx, w = _route(z, 4)
    assert _np.all(_np.diff(w, axis=1) <= 1e-15), "weights should be in descending order"
    _np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1e-12)
    for k in (0, 7):
        try:
            topk_route(z, k)
        except ValueError:
            continue
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"k={k} raised {type(e).__name__}, expected ValueError")
        raise AssertionError(f"k={k} with N=6 should raise ValueError")


def test_moe_by_hand():
    "moe_forward by hand: x=[1,2], logits [0, ln2, ln4], experts = 1×, 2×, 3× relu → top-2 output 2/3·[3,6] + 1/3·[2,4] = [8/3, 16/3]"
    x = _np.array([[1.0, 2.0]])
    W_r = _np.array([[0.0, _L2, _L4], [0.0, 0.0, 0.0]])
    I = _np.eye(2)
    experts = [(I, 1 * I), (I, 2 * I), (I, 3 * I)]
    y = _np.asarray(moe_forward(x, W_r, experts, 2), dtype=float)
    assert y.shape == (1, 2), f"y has shape {y.shape}, expected (1, 2)"
    _np.testing.assert_allclose(y, [[8 / 3, 16 / 3]], rtol=1e-12)
    y1 = _np.asarray(moe_forward(x, W_r, experts, 1), dtype=float)
    _np.testing.assert_allclose(y1, [[3.0, 6.0]], rtol=1e-12, err_msg="top-1 with renorm: weight 1 on expert 2")
    y0 = _np.asarray(moe_forward(x, W_r, experts, 1, renorm=False), dtype=float)
    _np.testing.assert_allclose(y0, [[12 / 7, 24 / 7]], rtol=1e-12, err_msg="Switch-style top-1: the raw probability 4/7 multiplies the output")


def test_moe_matches_loop():
    "moe_forward = a plain per-token loop over the chosen experts, for k = 1, 2, 3 and renorm on and off (T=37, d=6, N=5)"
    T, d, h, N = 37, 6, 10, 5
    x = _rng.normal(0, 1, (T, d))
    W_r = _rng.normal(0, 1, (d, N))
    ex = _experts(N, d, h)
    for k in (1, 2, 3):
        for renorm in (True, False):
            got = _np.asarray(moe_forward(x, W_r, ex, k, renorm), dtype=float)
            assert got.shape == (T, d), f"shape {got.shape}, expected {(T, d)}"
            _np.testing.assert_allclose(got, _dense_loop(x, W_r, ex, k, renorm), rtol=1e-10, atol=1e-10, err_msg=f"k={k}, renorm={renorm}")


def test_moe_k_equals_n():
    "k = N reduces to a softmax-weighted ensemble of all experts: y = sum_i softmax(x W_r)_i · E_i(x)"
    T, d, h, N = 11, 4, 7, 4
    x = _rng.normal(0, 1, (T, d))
    W_r = _rng.normal(0, 1, (d, N))
    ex = _experts(N, d, h)
    p = _soft(x @ W_r)
    want = sum(p[:, [i]] * (_np.maximum(x @ W1, 0) @ W2) for i, (W1, W2) in enumerate(ex))
    for renorm in (True, False):
        got = _np.asarray(moe_forward(x, W_r, ex, N, renorm), dtype=float)
        _np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12, err_msg=f"renorm={renorm}")


def test_aux_uniform_and_collapse():
    "switch_aux_loss = 1 under uniform routing (any N, top-1 and top-2), = N when every token goes to one expert with probability 1"
    for N in (2, 4, 8, 16):
        T = 4 * N
        probs = _np.full((T, N), 1 / N)
        idx = _np.arange(T) % N
        assert abs(switch_aux_loss(probs, idx, N) - 1.0) < 1e-12, f"N={N}, top-1 uniform: expected 1"
        idx2 = _np.stack([_np.arange(T) % N, (_np.arange(T) + 1) % N], axis=1)
        assert abs(switch_aux_loss(probs, idx2, N) - 1.0) < 1e-12, f"N={N}, top-2 uniform (count both choices): expected 1"
        onehot = _np.zeros((T, N)); onehot[:, 0] = 1
        assert abs(switch_aux_loss(onehot, _np.zeros(T, dtype=int), N) - N) < 1e-12, f"N={N}, collapsed: expected {N}"


def test_aux_by_hand():
    "aux by hand: 4 experts, loads 4, 2, 2, 0 of 8 tokens, mean probs 0.4, 0.3, 0.2, 0.1 → 4 × 0.325 = 1.3; uniform loads → 1; top-2 on experts 0 and 1 → 1.4"
    P = _np.array([0.4, 0.3, 0.2, 0.1])
    probs = _np.tile(P, (8, 1))
    idx = _np.array([0, 0, 0, 0, 1, 1, 2, 2])
    assert abs(switch_aux_loss(probs, idx, 4) - 1.3) < 1e-12, f"got {switch_aux_loss(probs, idx, 4)}, expected 1.3"
    idx_u = _np.array([0, 0, 1, 1, 2, 2, 3, 3])
    assert abs(switch_aux_loss(probs, idx_u, 4) - 1.0) < 1e-12, "with uniform f the loss is N · sum(P)/N = 1 whatever P is"
    idx2 = _np.array([[0, 1]] * 8)
    got = switch_aux_loss(probs, idx2, 4)
    assert abs(got - 1.4) < 1e-12, f"top-2, every token picks experts 0 and 1: f = (0.5, 0.5, 0, 0) → 4 × 0.35 = 1.4, got {got} (count both choices, divide by T·k)"


def test_capacity():
    "expert_capacity = ceil(cf · k · T / N): (4096, 64, k=2, 1.25) → 160; (4096, 64, k=1, 1.25) → 80; (10, 4, 1, 1.0) → 3"
    for args, want in [((4096, 64, 2, 1.25), 160), ((4096, 64, 1, 1.25), 80), ((10, 4, 1, 1.0), 3), ((8, 4, 1, 1.0), 2), ((96, 8, 2, 1.25), 30)]:
        got = expert_capacity(*args)
        assert int(got) == want and float(got) == want, f"expert_capacity{args} = {got}, expected {want}"


def test_dispatch_by_hand():
    "dispatch by hand: idx [0, 0, 0, 1], capacity 2 → kept [T, T, F, T], load [3, 1]; the LATER token is dropped"
    got = dispatch_with_capacity(_np.array([0, 0, 0, 1]), 2, 2)
    assert isinstance(got, tuple) and len(got) == 2, "dispatch_with_capacity should return (kept, load)"
    kept, load = _np.asarray(got[0]), _np.asarray(got[1])
    assert kept.shape == (4,), f"kept has shape {kept.shape}, expected (4,) (same as idx)"
    assert kept.tolist() == [True, True, False, True], f"kept {kept.tolist()}"
    assert load.tolist() == [3, 1], f"load {load.tolist()}: expected the requested counts [3, 1]"


def test_dispatch_top2_order():
    "top-2 dispatch walks tokens in order, slots in order: [[0,1],[1,0],[0,1]] with capacity 2 → token 2 loses both slots"
    kept, load = dispatch_with_capacity(_np.array([[0, 1], [1, 0], [0, 1]]), 2, 2)
    kept, load = _np.asarray(kept), _np.asarray(load)
    assert kept.shape == (3, 2), f"kept has shape {kept.shape}, expected (3, 2)"
    assert kept.tolist() == [[True, True], [True, True], [False, False]], f"kept {kept.tolist()}"
    assert load.tolist() == [3, 3], f"load {load.tolist()}"
    kept, load = dispatch_with_capacity(_np.array([[2, 0], [2, 1], [0, 2]]), 3, 1)
    assert _np.asarray(kept).tolist() == [[True, True], [False, True], [False, False]], f"kept {_np.asarray(kept).tolist()}"


def test_dispatch_drop_counts():
    "drops = sum over experts of max(0, load − capacity); kept per expert = min(load, capacity), random top-2 routing (T=200, N=8)"
    idx = _np.stack([_rng.integers(0, 8, 200), _rng.integers(0, 8, 200)], axis=1)
    for cap in (5, 20, 50, 400):
        kept, load = dispatch_with_capacity(idx, 8, cap)
        kept, load = _np.asarray(kept), _np.asarray(load)
        want_load = _np.bincount(idx.ravel(), minlength=8)
        assert load.tolist() == want_load.tolist(), f"cap={cap}: load {load.tolist()}"
        assert int((~kept).sum()) == int(_np.maximum(want_load - cap, 0).sum()), f"cap={cap}: wrong number of drops"
        per = [int(kept[idx == e].sum()) for e in range(8)]
        assert per == _np.minimum(want_load, cap).tolist(), f"cap={cap}: kept per expert {per}"


def test_inputs_unchanged():
    "inputs are not modified in place (logits, x, W_r, experts, probs, idx)"
    z = _rng.normal(0, 1, (9, 5)); z0 = z.copy()
    topk_route(z, 2)
    x = _rng.normal(0, 1, (9, 3)); W_r = _rng.normal(0, 1, (3, 5)); ex = _experts(5, 3, 4)
    x0, W0, ex0 = x.copy(), W_r.copy(), [(a.copy(), b.copy()) for a, b in ex]
    moe_forward(x, W_r, ex, 2)
    p = _soft(z); p0 = p.copy(); idx = _np.argmax(p, axis=1); i0 = idx.copy()
    switch_aux_loss(p, idx, 5)
    dispatch_with_capacity(idx, 5, 1)
    assert _np.array_equal(z, z0) and _np.array_equal(x, x0) and _np.array_equal(W_r, W0), "an input array was changed"
    assert all(_np.array_equal(a, c) and _np.array_equal(b, d) for (a, b), (c, d) in zip(ex, ex0)), "expert weights were changed"
    assert _np.array_equal(p, p0) and _np.array_equal(idx, i0), "probs or idx were changed"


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
