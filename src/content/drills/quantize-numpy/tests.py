# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ints(q):
    q = _np.asarray(q)
    assert _np.issubdtype(q.dtype, _np.integer), f"q has dtype {q.dtype}, expected an integer dtype"
    return q


def _per_group_deq(q, scales, g):
    return _np.asarray(q, dtype=float) * _np.repeat(_np.asarray(scales, dtype=float), g, axis=-1)


def test_sym_example():
    "quantize_sym matches the worked example: scale 1/7, codes [-7, -2, 0, 1, 4]"
    q, s = quantize_sym(_np.array([-1.0, -0.3, 0.0, 0.2, 0.6]), 4)
    assert abs(float(s) - 1 / 7) < 1e-12, f"scale {s}, expected 1/7"
    assert _ints(q).tolist() == [-7, -2, 0, 1, 4], f"got {_np.asarray(q).tolist()}"


def test_sym_range():
    "quantize_sym: codes stay in ±(2^(b-1) - 1) and the largest |x| maps to ±qmax"
    x = _rng.normal(0, 1, 1000)
    for bits in (8, 4, 3, 2):
        q, s = quantize_sym(x, bits)
        q = _ints(q)
        qmax = 2 ** (bits - 1) - 1
        assert q.min() >= -qmax and q.max() <= qmax, f"{bits} bits: codes {q.min()}..{q.max()}, expected within ±{qmax}"
        i = int(_np.argmax(_np.abs(x)))
        assert abs(int(q[i])) == qmax, f"{bits} bits: the largest |x| got code {q[i]}, expected ±{qmax}"
        assert abs(float(s) - _np.abs(x).max() / qmax) < 1e-12, f"{bits} bits: wrong scale {s}"


def test_dequantize():
    "dequantize = scale * (q - zero_point), default zero point 0, broadcasts"
    _np.testing.assert_allclose(dequantize(_np.array([-3, 1, 2, 7]), 0.2), [-0.6, 0.2, 0.4, 1.4], atol=1e-12)
    _np.testing.assert_allclose(dequantize(_np.array([0, 5, 15]), 0.2, 5), [-1.0, 0.0, 2.0], atol=1e-12)
    got = dequantize(_np.array([[1, 2], [3, 4]]), _np.array([[1.0], [0.5]]))
    _np.testing.assert_allclose(got, [[1, 2], [1.5, 2]], atol=1e-12)


def test_round_trip_sym():
    "symmetric round trip: |x - x_hat| <= scale / 2 for 8 and 4 bits"
    x = _rng.normal(0, 0.05, 4096)
    for bits in (8, 4):
        q, s = quantize_sym(x, bits)
        err = _np.abs(x - dequantize(q, s))
        assert err.max() <= float(s) / 2 + 1e-12, f"{bits} bits: max error {err.max():.3g} > scale/2 = {float(s) / 2:.3g}"


def test_asym_example():
    "quantize_asym matches the worked example: [-1, 0, 0.4, 2] at 4 bits -> scale 0.2, zero point 5, codes [0, 5, 7, 15]"
    q, s, z = quantize_asym(_np.array([-1.0, 0.0, 0.4, 2.0]), 4)
    assert abs(float(s) - 0.2) < 1e-12, f"scale {s}, expected 0.2"
    assert int(z) == 5, f"zero point {z}, expected 5"
    assert _ints(q).tolist() == [0, 5, 7, 15], f"got {_np.asarray(q).tolist()}"


def test_asym_range_round_trip():
    "asymmetric: codes in [0, 2^b - 1], real 0 is exact, error <= scale / 2"
    for x in (_rng.uniform(-0.3, 2.0, 2000), _rng.uniform(0.5, 3.0, 2000), _rng.uniform(-4.0, -1.0, 2000)):
        for bits in (8, 4):
            q, s, z = quantize_asym(x, bits)
            q = _ints(q)
            assert q.min() >= 0 and q.max() <= 2 ** bits - 1, f"{bits} bits: codes {q.min()}..{q.max()}"
            assert float(int(z)) == float(z), f"zero point {z} is not an integer"
            assert float(dequantize(_np.array([z]), s, z)[0]) == 0.0, "the zero point must dequantize to exactly 0"
            err = _np.abs(x - dequantize(q, s, z))
            assert err.max() <= float(s) / 2 + 1e-9, f"{bits} bits: max error {err.max():.3g} > scale/2 = {float(s) / 2:.3g}"


def test_all_zero():
    "all-zero input: no NaN or inf, codes 0, dequantized zeros (sym, asym and per-group)"
    z = _np.zeros(8)
    q, s = quantize_sym(z, 4)
    assert _np.isfinite(s) and _np.all(_ints(q) == 0), f"sym gave scale {s}, codes {_np.asarray(q).tolist()}"
    q, s, zp = quantize_asym(z, 4)
    x_hat = dequantize(q, s, zp)
    assert _np.all(_np.isfinite(x_hat)) and _np.all(x_hat == 0), f"asym gave {x_hat}"
    w = _np.concatenate([_np.zeros(4), _np.array([0.5, -1.0, 0.25, 0.75])])[None, :]
    q, sc = quantize_per_group(w, 4, 4)
    x_hat = _per_group_deq(q, sc, 4)
    assert _np.all(_np.isfinite(_np.asarray(sc, dtype=float))), f"scales {sc}"
    assert _np.all(x_hat[0, :4] == 0), f"the all-zero group came back as {x_hat[0, :4]}"


def test_per_group_shapes():
    "quantize_per_group: shapes (4, 64) -> q (4, 64), scales (4, 4); scale = group max / qmax; bad size -> ValueError"
    w = _rng.normal(0, 1, (4, 64))
    q, sc = quantize_per_group(w, 4, 16)
    assert _np.shape(q) == (4, 64), f"q shape {_np.shape(q)}"
    assert _np.shape(sc) == (4, 4), f"scales shape {_np.shape(sc)}, expected (4, 4)"
    want = _np.abs(w.reshape(4, 4, 16)).max(axis=-1) / 7
    _np.testing.assert_allclose(sc, want, rtol=1e-12)
    q1, sc1 = quantize_per_group(w[0], 4, 16)
    assert _np.shape(sc1) == (4,), f"1-D input: scales shape {_np.shape(sc1)}, expected (4,)"
    try:
        quantize_per_group(w, 4, 24)
    except ValueError:
        pass
    else:
        raise AssertionError("group_size 24 does not divide 64: expected ValueError")


def test_per_group_beats_tensor():
    "with outliers, per-group (32) error is far below per-tensor error at 4 bits, and within scale/2"
    w = _rng.normal(0, 0.02, (16, 256))
    w[3, 17] = 1.0
    w[11, 200] = -0.8
    q, s = quantize_sym(w, 4)
    mse_tensor = float(_np.mean((w - dequantize(q, s)) ** 2))
    q, sc = quantize_per_group(w, 4, 32)
    x_hat = _per_group_deq(q, sc, 32)
    mse_group = float(_np.mean((w - x_hat) ** 2))
    assert mse_group * 10 < mse_tensor, f"per-group MSE {mse_group:.3g} vs per-tensor {mse_tensor:.3g}: expected 10x lower"
    bound = _np.repeat(_np.asarray(sc, dtype=float), 32, axis=-1) / 2 + 1e-12
    assert _np.all(_np.abs(w - x_hat) <= bound), "per-group error exceeds half a step somewhere"


def test_effective_bits():
    "effective_bits: 4.125 (g128, FP16 scale), 4.25 (+ FP16 zero), MXFP4 4.25, NVFP4 4.5"
    cases = [((4, 128), 4.125), ((4, 128, 16, 16), 4.25), ((4, 32, 8), 4.25), ((4, 16, 8), 4.5), ((8, 64, 16), 8.25)]
    for args, want in cases:
        got = effective_bits(*args)
        assert abs(got - want) < 1e-12, f"effective_bits{args} = {got}, expected {want}"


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
