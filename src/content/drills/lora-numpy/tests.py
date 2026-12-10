# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _layer(d_out=6, d_in=5, r=2, alpha=8.0, random_b=True):
    W = _rng.normal(size=(d_out, d_in))
    layer = LoRALinear(W.copy(), r, alpha, rng=_np.random.default_rng(1))
    if random_b:
        layer.A = _rng.normal(size=(r, d_in))
        layer.B = _rng.normal(size=(d_out, r))
    return layer, W


def _ref(layer, x, W):
    s = layer.alpha / layer.r
    return x @ W.T + s * x @ layer.A.T @ layer.B.T


def test_init_shapes():
    "init: A is (r, d_in) and random, B is (d_out, r) and all zeros, scale = alpha / r"
    layer = LoRALinear(_rng.normal(size=(7, 3)), 2, 16.0, rng=_np.random.default_rng(2))
    assert _np.shape(layer.A) == (2, 3), f"A has shape {_np.shape(layer.A)}, expected (2, 3)"
    assert _np.shape(layer.B) == (7, 2), f"B has shape {_np.shape(layer.B)}, expected (7, 2)"
    assert _np.all(layer.B == 0), "B must start at zero"
    assert _np.any(layer.A != 0), "A must start random, not zero (otherwise nothing ever learns)"
    assert abs(layer.scale - 8.0) < 1e-12, f"scale is {layer.scale}, expected alpha / r = 16 / 2 = 8"


def test_zero_init_is_base():
    "at init the layer gives exactly x @ W.T, also for (batch, seq, d_in) input"
    W = _rng.normal(size=(4, 6))
    layer = LoRALinear(W.copy(), 3, 6.0, rng=_np.random.default_rng(3))
    x = _rng.normal(size=(5, 6))
    y = layer.forward(x)
    assert _np.shape(y) == (5, 4), f"output shape {_np.shape(y)}, expected (5, 4)"
    _np.testing.assert_allclose(y, x @ W.T, atol=1e-12)
    x3 = _rng.normal(size=(2, 3, 6))
    y3 = layer.forward(x3)
    assert _np.shape(y3) == (2, 3, 4), f"output shape {_np.shape(y3)}, expected (2, 3, 4)"
    _np.testing.assert_allclose(y3, x3 @ W.T, atol=1e-12)


def test_forward_formula():
    "forward = x W^T + (alpha / r) x A^T B^T with trained A and B"
    for r, alpha in [(2, 8.0), (4, 4.0), (1, 32.0)]:
        layer, W = _layer(r=r, alpha=alpha)
        x = _rng.normal(size=(3, 5))
        _np.testing.assert_allclose(layer.forward(x), _ref(layer, x, W), atol=1e-10,
                                    err_msg=f"r = {r}, alpha = {alpha}")


def test_num_params():
    "num_trainable_params = r × (d_in + d_out); W does not count"
    layer = LoRALinear(_np.zeros((12, 10)), 3, 6.0)
    assert layer.num_trainable_params() == 66, f"got {layer.num_trainable_params()}, expected 3 × (10 + 12) = 66"
    layer = LoRALinear(_np.zeros((1024, 512)), 8, 16.0)
    assert layer.num_trainable_params() == 12288, f"got {layer.num_trainable_params()}, expected 8 × 1536 = 12288"


def test_merge_same_output():
    "after merge(), W = W0 + (alpha / r) B A and forward gives the same output"
    layer, W = _layer()
    x = _rng.normal(size=(4, 5))
    before = layer.forward(x)
    layer.merge()
    assert layer.merged, "merged flag should be True after merge()"
    _np.testing.assert_allclose(layer.W, W + (layer.alpha / layer.r) * layer.B @ layer.A, atol=1e-12)
    _np.testing.assert_allclose(layer.forward(x), before, atol=1e-10)


def test_merge_roundtrip():
    "unmerge() restores W; merging twice adds the update once; unmerge when not merged does nothing"
    layer, W = _layer()
    layer.unmerge()
    _np.testing.assert_allclose(layer.W, W, atol=1e-12, err_msg="unmerge before merge changed W")
    layer.merge()
    layer.merge()
    _np.testing.assert_allclose(layer.W, W + (layer.alpha / layer.r) * layer.B @ layer.A, atol=1e-12,
                                err_msg="second merge() added the update again")
    layer.unmerge()
    assert not layer.merged, "merged flag should be False after unmerge()"
    _np.testing.assert_allclose(layer.W, W, atol=1e-12, err_msg="merge + unmerge did not give back W")


def test_grad_at_init():
    "at init (B = 0): dA = 0 but dB is not, so training can start"
    layer = LoRALinear(_rng.normal(size=(6, 5)), 2, 4.0, rng=_np.random.default_rng(4))
    x, g = _rng.normal(size=(3, 5)), _rng.normal(size=(3, 6))
    dx, dA, dB = layer.backward(x, g)
    assert _np.shape(dA) == (2, 5) and _np.shape(dB) == (6, 2), f"shapes dA {_np.shape(dA)}, dB {_np.shape(dB)}"
    assert _np.allclose(dA, 0), "with B = 0, dL/dA should be exactly zero"
    assert not _np.allclose(dB, 0), "dL/dB should not be zero at init"
    _np.testing.assert_allclose(dx, g @ layer.W, atol=1e-12, err_msg="at init dx is just grad_y @ W")


def test_grad_finite_diff():
    "dx, dA, dB match finite differences of L = sum(y * G)"
    layer, _ = _layer(d_out=4, d_in=3, r=2, alpha=6.0)
    x, G = _rng.normal(size=(5, 3)), _rng.normal(size=(5, 4))
    dx, dA, dB = layer.backward(x, G)
    assert _np.shape(dx) == x.shape, f"dx shape {_np.shape(dx)}, expected {x.shape}"
    eps = 1e-6

    def num_grad(arr, f):
        out = _np.zeros_like(arr)
        for idx in _np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + eps; up = f()
            arr[idx] = old - eps; dn = f()
            arr[idx] = old
            out[idx] = (up - dn) / (2 * eps)
        return out

    loss = lambda: float(_np.sum(layer.forward(x) * G))
    _np.testing.assert_allclose(dA, num_grad(layer.A, loss), rtol=1e-5, atol=1e-6, err_msg="dA")
    _np.testing.assert_allclose(dB, num_grad(layer.B, loss), rtol=1e-5, atol=1e-6, err_msg="dB")
    _np.testing.assert_allclose(dx, num_grad(x, loss), rtol=1e-5, atol=1e-6, err_msg="dx")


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
