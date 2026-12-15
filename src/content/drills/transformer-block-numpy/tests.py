# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_rms(x, w, eps=1e-6):
    return x / _np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def _ref_ffn(x, wg, wu, wd):
    g = x @ wg
    return ((g / (1 + _np.exp(-g))) * (x @ wu)) @ wd


def _ref_attn(x, wq, wk, wv, wo, h):
    # head by head, token by token: slow but obviously right
    T, d = x.shape
    dh = d // h
    q, k, v = x @ wq, x @ wk, x @ wv
    out = _np.zeros((T, d))
    for j in range(h):
        sl = slice(j * dh, (j + 1) * dh)
        for t in range(T):
            s = _np.array([q[t, sl] @ k[u, sl] / _np.sqrt(dh) for u in range(t + 1)])
            w = _np.exp(s - s.max())
            w /= w.sum()
            out[t, sl] = w @ v[: t + 1, sl]
    return out @ wo


def _params(d=16, h=4, dff=40, zero=False, scale=0.3):
    def m(a, b):
        return _np.zeros((a, b)) if zero else _rng.normal(0, scale, (a, b))
    return {
        "norm1": _rng.normal(1, 0.1, d), "wq": m(d, d), "wk": m(d, d), "wv": m(d, d), "wo": m(d, d), "n_heads": h,
        "norm2": _rng.normal(1, 0.1, d), "w_gate": m(d, dff), "w_up": m(d, dff), "w_down": m(dff, d),
    }


def _ref_block(x, p):
    h = x + _ref_attn(_ref_rms(x, p["norm1"]), p["wq"], p["wk"], p["wv"], p["wo"], p["n_heads"])
    return h + _ref_ffn(_ref_rms(h, p["norm2"]), p["w_gate"], p["w_up"], p["w_down"])


def test_rms_norm():
    "rms_norm: hand example [3, 4] → [0.849, 1.131]; matches a reference; keeps the shape"
    got = rms_norm(_np.array([[3.0, 4.0]]), _np.ones(2), eps=0.0)
    _np.testing.assert_allclose(got, [[3 / _np.sqrt(12.5), 4 / _np.sqrt(12.5)]], atol=1e-12)
    x, w = _rng.normal(2, 3, (5, 16)), _rng.normal(1, 0.2, 16)
    out = rms_norm(x, w)
    assert _np.shape(out) == (5, 16), f"shape {_np.shape(out)}, expected (5, 16)"
    _np.testing.assert_allclose(out, _ref_rms(x, w), rtol=1e-9, atol=1e-12)


def test_swiglu():
    "swiglu_ffn: (silu(x·W_gate) ⊙ x·W_up)·W_down, shape (T, d)"
    x = _rng.normal(0, 1, (6, 8))
    wg, wu, wd = _rng.normal(0, 0.5, (8, 20)), _rng.normal(0, 0.5, (8, 20)), _rng.normal(0, 0.5, (20, 8))
    out = swiglu_ffn(x, wg, wu, wd)
    assert _np.shape(out) == (6, 8), f"shape {_np.shape(out)}, expected (6, 8)"
    _np.testing.assert_allclose(out, _ref_ffn(x, wg, wu, wd), rtol=1e-9, atol=1e-12)
    z = swiglu_ffn(_np.zeros((2, 8)), wg, wu, wd)
    _np.testing.assert_allclose(z, 0, atol=1e-15, err_msg="x = 0 must give 0 (silu(0) = 0)")


def test_attention_shape_one_head():
    "attention, 1 head: output shape (T, d) and matches a reference"
    x = _rng.normal(0, 1, (5, 8))
    w = [_rng.normal(0, 0.4, (8, 8)) for _ in range(4)]
    out = causal_self_attention(x, *w, 1)
    assert _np.shape(out) == (5, 8), f"shape {_np.shape(out)}, expected (5, 8)"
    _np.testing.assert_allclose(out, _ref_attn(x, *w, 1), rtol=1e-8, atol=1e-10)


def test_attention_heads():
    "attention, 4 heads: heads split along the feature axis, scaled by √(head size)"
    x = _rng.normal(0, 1, (7, 16))
    w = [_rng.normal(0, 0.4, (16, 16)) for _ in range(4)]
    _np.testing.assert_allclose(causal_self_attention(x, *w, 4), _ref_attn(x, *w, 4), rtol=1e-8, atol=1e-10)


def test_attention_first_token():
    "the first token can only see itself: its output is (x₀·W_V)·W_O"
    x = _rng.normal(0, 1, (4, 8))
    w = [_rng.normal(0, 0.4, (8, 8)) for _ in range(4)]
    out = causal_self_attention(x, *w, 2)
    _np.testing.assert_allclose(out[0], (x[0] @ w[2]) @ w[3], rtol=1e-9, atol=1e-12)


def test_attention_causal():
    "changing a future token does not change earlier outputs"
    x = _rng.normal(0, 1, (6, 8))
    w = [_rng.normal(0, 0.4, (8, 8)) for _ in range(4)]
    a = causal_self_attention(x, *w, 2)
    y = x.copy()
    y[4] += 5.0
    b = causal_self_attention(y, *w, 2)
    _np.testing.assert_allclose(a[:4], b[:4], atol=1e-12, err_msg="positions 0..3 must not see token 4")
    assert not _np.allclose(a[4:], b[4:]), "positions 4 and 5 should change"


def test_attention_stable():
    "large scores do not overflow (stable softmax)"
    x = _rng.normal(0, 1, (4, 8)) * 100
    w = [_np.eye(8) * 3 for _ in range(4)]
    out = causal_self_attention(x, *w, 2)
    assert _np.all(_np.isfinite(out)), "got inf or NaN"


def test_block_residual_identity():
    "with all projection weights zero, the block returns x unchanged (residual path)"
    x = _rng.normal(0, 1, (5, 16))
    out = decoder_block(x, _params(zero=True))
    assert _np.shape(out) == x.shape, f"shape {_np.shape(out)}, expected {x.shape}"
    _np.testing.assert_allclose(out, x, atol=1e-12)


def test_block_reference():
    "decoder_block matches a pre-norm reference: x + attn(norm(x)), then h + ffn(norm(h))"
    x = _rng.normal(0, 1, (6, 16))
    p = _params()
    _np.testing.assert_allclose(decoder_block(x, p), _ref_block(x, p), rtol=1e-8, atol=1e-10)


def test_block_causal():
    "the whole block is causal and does not modify its input in place"
    x = _rng.normal(0, 1, (6, 16))
    keep = x.copy()
    p = _params()
    a = decoder_block(x, p)
    assert _np.array_equal(x, keep), "x was modified in place"
    y = x.copy()
    y[5] = _rng.normal(0, 1, 16)
    b = decoder_block(y, p)
    _np.testing.assert_allclose(a[:5], b[:5], atol=1e-12, err_msg="positions 0..4 must not depend on token 5")


def test_count_params():
    "count_params: Llama 2 7B = 6,738,415,616; Llama 3 8B (8 KV heads) = 8,030,261,248; tying removes vocab × d"
    got = count_params(4096, 32, 11008, 32000, 32)
    assert got == 6_738_415_616, f"Llama 2 7B: got {got:,}, expected 6,738,415,616"
    got = count_params(4096, 32, 14336, 128256, 32, n_kv_heads=8)
    assert got == 8_030_261_248, f"Llama 3 8B: got {got:,}, expected 8,030,261,248"
    small = count_params(64, 4, 176, 1000, 2)
    tied = count_params(64, 4, 176, 1000, 2, tied=True)
    assert small - tied == 1000 * 64, f"tying should save vocab × d = 64,000, saved {small - tied:,}"
    # 2 layers × (4·64² + 3·64·176 + 2·64) + 1000·64 + 64 + 1000·64
    assert small == 2 * (4 * 64 * 64 + 3 * 64 * 176 + 128) + 128_064, f"small model: got {small:,}"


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
