# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_bn(x, gamma, beta, rm, rv, training, momentum, eps):
    # channel by channel, with numpy's own mean / var (two-pass); PyTorch's conventions
    x = _np.asarray(x, dtype=float)
    out = _np.empty_like(x)
    rm2, rv2 = _np.array(rm, dtype=float), _np.array(rv, dtype=float)
    for c in range(x.shape[1]):
        v = x[:, c]
        if training:
            m, var = v.mean(), v.var()
            rm2[c] = (1 - momentum) * rm[c] + momentum * m
            rv2[c] = (1 - momentum) * rv[c] + momentum * v.var(ddof=1)
        else:
            m, var = rm[c], rv[c]
        out[:, c] = gamma[c] * (v - m) / _np.sqrt(var + eps) + beta[c]
    return out, rm2, rv2


def _ref_ln(x, g, b, eps):
    flat = _np.asarray(x, dtype=float).reshape(-1, _np.shape(x)[-1])
    rows = [(r - r.mean()) / _np.sqrt(r.var() + eps) for r in flat]
    return (_np.array(rows) * g + b).reshape(_np.shape(x))


def _ref_rms(x, w, eps):
    flat = _np.asarray(x, dtype=float).reshape(-1, _np.shape(x)[-1])
    rows = [r / _np.sqrt((r * r).mean() + eps) for r in flat]
    return (_np.array(rows) * w).reshape(_np.shape(x))


def _params(c):
    return _rng.normal(1, 0.3, c), _rng.normal(0, 0.5, c), _rng.normal(0, 1, c), _rng.uniform(0.5, 2, c)


def _check_bn(x, training, momentum=0.1, eps=1e-5):
    g, b, rm, rv = _params(x.shape[1])
    got = batchnorm_forward(x, g, b, rm, rv, training=training, momentum=momentum, eps=eps)
    assert isinstance(got, tuple) and len(got) == 3, "return (out, new_running_mean, new_running_var)"
    out, nrm, nrv = got
    want = _ref_bn(x, g, b, rm, rv, training, momentum, eps)
    assert _np.shape(out) == x.shape, f"out shape {_np.shape(out)}, expected {x.shape}"
    assert _np.shape(nrm) == (x.shape[1],) and _np.shape(nrv) == (x.shape[1],), f"running stats should have shape ({x.shape[1]},)"
    _np.testing.assert_allclose(out, want[0], rtol=1e-7, atol=1e-9, err_msg="output")
    _np.testing.assert_allclose(nrm, want[1], rtol=1e-7, atol=1e-12, err_msg="running_mean")
    _np.testing.assert_allclose(nrv, want[2], rtol=1e-7, atol=1e-12, err_msg="running_var")


def test_bn_2d_train():
    "BatchNorm (N, C), training: per-channel stats over the batch, matches a reference"
    _check_bn(_rng.normal(3, 2, (16, 5)), training=True)
    _check_bn(_rng.normal(-1, 0.1, (2, 3)), training=True, momentum=0.3)


def test_bn_4d_train():
    "BatchNorm (N, C, H, W), training: stats over N, H and W for each channel"
    _check_bn(_rng.normal(1, 3, (4, 3, 5, 6)), training=True)
    _check_bn(_rng.normal(0, 1, (1, 2, 3, 3)), training=True, momentum=0.05)   # batch 1 is fine: 9 values per channel


def test_bn_running_update():
    "running stats: (1 − m)·running + m·batch, unbiased variance; hand example [1, 3]"
    x = _np.array([[1.0], [3.0]])
    out, rm, rv = batchnorm_forward(x, _np.ones(1), _np.zeros(1), _np.zeros(1), _np.ones(1), training=True, momentum=0.1, eps=0.0)
    _np.testing.assert_allclose(out.ravel(), [-1, 1], atol=1e-12, err_msg="mean 2, biased var 1 -> [-1, 1]")
    _np.testing.assert_allclose(rm, [0.2], atol=1e-12, err_msg="running_mean = 0.9·0 + 0.1·2")
    _np.testing.assert_allclose(rv, [1.1], atol=1e-12, err_msg="running_var = 0.9·1 + 0.1·2 (unbiased var of [1, 3] is 2)")


def test_bn_eval():
    "eval mode uses the running stats, keeps them unchanged, works for a single sample"
    _check_bn(_rng.normal(0, 1, (6, 4)), training=False)
    _check_bn(_rng.normal(0, 1, (2, 3, 4, 4)), training=False)
    x = _rng.normal(0, 1, (8, 3))
    g, b, rm, rv = _params(3)
    full, _, _ = batchnorm_forward(x, g, b, rm, rv, training=False)
    one, _, _ = batchnorm_forward(x[3:4], g, b, rm, rv, training=False)
    _np.testing.assert_allclose(one, full[3:4], atol=1e-12, err_msg="in eval mode a sample's output must not depend on the rest of the batch")


def test_bn_no_inplace():
    "inputs and running stats are not modified in place"
    x = _rng.normal(0, 1, (5, 3, 2, 2))
    g, b, rm, rv = _params(3)
    copies = [a.copy() for a in (x, g, b, rm, rv)]
    for training in (True, False):
        batchnorm_forward(x, g, b, rm, rv, training=training)
    for a, c, name in zip((x, g, b, rm, rv), copies, ("x", "gamma", "beta", "running_mean", "running_var")):
        assert _np.array_equal(a, c), f"{name} was modified in place"


def test_bn_batch_one():
    "training with one value per channel raises ValueError, like PyTorch"
    g, b, rm, rv = _params(4)
    try:
        batchnorm_forward(_rng.normal(0, 1, (1, 4)), g, b, rm, rv, training=True)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for x of shape (1, 4) in training mode")


def test_bn_constant():
    "a constant channel gives beta, not NaN: eps keeps the division safe"
    x = _np.full((4, 2, 3, 3), 7.0)
    out, _, rv = batchnorm_forward(x, _np.array([2.0, 3.0]), _np.array([0.5, -1.0]), _np.zeros(2), _np.ones(2), training=True)
    assert not _np.any(_np.isnan(out)), "got NaN"
    _np.testing.assert_allclose(out[:, 0], 0.5, atol=1e-9)
    _np.testing.assert_allclose(out[:, 1], -1.0, atol=1e-9)
    _np.testing.assert_allclose(rv, [0.9, 0.9], atol=1e-12, err_msg="running_var = 0.9·1 + 0.1·0")


def test_ln_reference():
    "LayerNorm over the last dimension matches a reference for 2-D and 3-D inputs"
    for shape in ((6, 8), (2, 5, 16), (3, 1)):
        x = _rng.normal(2, 3, shape)
        g, b = _rng.normal(1, 0.3, shape[-1]), _rng.normal(0, 0.5, shape[-1])
        got = layernorm_forward(x, g, b, eps=1e-5)
        assert _np.shape(got) == shape, f"shape {_np.shape(got)}, expected {shape}"
        _np.testing.assert_allclose(got, _ref_ln(x, g, b, 1e-5), rtol=1e-7, atol=1e-9)


def test_ln_independent():
    "LayerNorm: each token is normalised on its own (mean 0, std 1 with γ = 1, β = 0)"
    x = _rng.normal(5, 4, (3, 7, 32))
    one = _np.ones(32)
    out = layernorm_forward(x, one, _np.zeros(32), eps=0.0)
    _np.testing.assert_allclose(out.mean(-1), 0, atol=1e-10)
    _np.testing.assert_allclose(out.std(-1), 1, atol=1e-10)
    part = layernorm_forward(x[1:2, 2:3], one, _np.zeros(32), eps=0.0)
    _np.testing.assert_allclose(part, out[1:2, 2:3], atol=1e-12, err_msg="a token's output must not depend on other tokens or samples")


def test_rms():
    "RMSNorm: hand example [3, 4] → [0.849, 1.131]; matches a reference; no mean subtraction"
    got = rmsnorm_forward(_np.array([3.0, 4.0]), _np.ones(2), eps=0.0)
    _np.testing.assert_allclose(got, [3 / _np.sqrt(12.5), 4 / _np.sqrt(12.5)], atol=1e-12)
    x = _rng.normal(1, 2, (2, 4, 16))
    w = _rng.normal(1, 0.2, 16)
    out = rmsnorm_forward(x, w, eps=1e-6)
    assert _np.shape(out) == x.shape, f"shape {_np.shape(out)}, expected {x.shape}"
    _np.testing.assert_allclose(out, _ref_rms(x, w, 1e-6), rtol=1e-7, atol=1e-9)
    c = rmsnorm_forward(_np.full((1, 4), 5.0), _np.ones(4), eps=0.0)
    _np.testing.assert_allclose(c, 1.0, atol=1e-12, err_msg="a constant row [5, 5, 5, 5] should give 1s (LayerNorm would give 0s)")


def test_stability():
    "numerically stable: values near 1e8 with std 1 still give std 1 (no E[x²] − E[x]²)"
    x = 1e8 + _rng.normal(0, 1, (64, 3))
    out, _, _ = batchnorm_forward(x, _np.ones(3), _np.zeros(3), _np.zeros(3), _np.ones(3), training=True, eps=1e-5)
    assert _np.all(_np.isfinite(out)), "got inf or NaN"
    _np.testing.assert_allclose(out.std(0), 1, atol=1e-3, err_msg="BatchNorm")
    y = 1e8 + _rng.normal(0, 1, (4, 64))
    ln = layernorm_forward(y, _np.ones(64), _np.zeros(64), eps=1e-5)
    assert _np.all(_np.isfinite(ln)), "LayerNorm gave inf or NaN"
    _np.testing.assert_allclose(ln.std(-1), 1, atol=1e-3, err_msg="LayerNorm")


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
