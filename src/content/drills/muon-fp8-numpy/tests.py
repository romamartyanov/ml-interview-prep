# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)
_a, _b, _c = 3.4445, -4.7750, 2.0315


def _phi(x):
    return _a * x + _b * x ** 3 + _c * x ** 5


def _ref_ns(G, steps=5):
    # the same iteration through the SVD: apply phi `steps` times to the normalised singular values
    U, s, Vt = _np.linalg.svd(G, full_matrices=False)
    s = s / (_np.linalg.norm(G) + 1e-7)
    for _ in range(steps):
        s = _phi(s)
    return U @ _np.diag(s) @ Vt


def test_ns_band():
    "Newton–Schulz, 5 steps: all singular values of a random 64×32 and 32×64 matrix land in [0.6, 1.25]"
    for shape in [(64, 32), (32, 64)]:
        G = _rng.normal(0, 1, shape)
        X = newton_schulz(G)
        assert X.shape == shape, f"shape {X.shape}, expected {shape}"
        s = _np.linalg.svd(X, compute_uv=False)
        assert s.min() > 0.6 and s.max() < 1.25, f"singular values in [{s.min():.3f}, {s.max():.3f}] for shape {shape}"


def test_ns_matches_svd():
    "Newton–Schulz = phi applied to each singular value (checked against an SVD), for 1 and 5 steps"
    G = _rng.normal(0, 1, (12, 7)) @ _np.diag([10, 5, 2, 1, 0.5, 0.2, 0.1])
    for k in (1, 5):
        _np.testing.assert_allclose(newton_schulz(G, steps=k), _ref_ns(G, k), atol=1e-6, err_msg=f"steps={k}")


def test_ns_by_hand():
    "one step on diag(0.6, 0.8) (Frobenius norm 1) gives diag(φ(0.6), φ(0.8)) ≈ diag(1.1933, 0.9765)"
    G = _np.array([[0.6, 0.0], [0.0, 0.8], [0.0, 0.0]])
    X = newton_schulz(G, steps=1)
    want = _np.array([[_phi(0.6), 0.0], [0.0, _phi(0.8)], [0.0, 0.0]])
    _np.testing.assert_allclose(X, want, atol=1e-5)
    assert abs(_phi(0.6) - 1.1933) < 1e-4 and abs(_phi(0.8) - 0.9765) < 1e-4


def test_ns_orthogonalises():
    "all directions get a similar size: condition number 300 → under 2, and the scale of G does not matter"
    G = _np.linalg.qr(_rng.normal(0, 1, (48, 16)))[0] @ _np.diag(_np.geomspace(30, 0.1, 16)) @ _np.linalg.qr(_rng.normal(0, 1, (16, 16)))[0]
    X = newton_schulz(G)
    s = _np.linalg.svd(X, compute_uv=False)
    assert s.max() / s.min() < 2, f"largest / smallest singular value after 5 steps: {s.max() / s.min():.2f}"
    _np.testing.assert_allclose(newton_schulz(1000 * G), X, atol=1e-6, err_msg="NS(1000·G) should equal NS(G)")


def test_muon_step():
    "Muon step: momentum, Nesterov, NS and the √max(1, rows/cols) factor match a reference (tall and wide W)"
    for shape in [(6, 3), (3, 6)]:
        W, G, M = (_rng.normal(0, 1, shape) for _ in range(3))
        got = muon_step(W, G, M, lr=0.02, beta=0.95, wd=0.1)
        assert isinstance(got, tuple) and len(got) == 2, "muon_step should return (W_new, M_new)"
        M2 = 0.95 * M + 0.05 * G
        U = 0.05 * G + 0.95 * M2
        W2 = W * (1 - 0.02 * 0.1) - 0.02 * max(1, shape[0] / shape[1]) ** 0.5 * _ref_ns(U)
        _np.testing.assert_allclose(got[1], M2, atol=1e-12, err_msg=f"M_new, shape {shape}")
        _np.testing.assert_allclose(got[0], W2, atol=1e-6, err_msg=f"W_new, shape {shape}")


def test_lion_step():
    "Lion: every weight moves by exactly lr (wd = 0); the sign comes from β1, the new momentum from β2"
    W = _rng.normal(0, 1, 8); G = _rng.normal(0, 1, 8); M = _rng.normal(0, 1, 8)
    W2, M2 = lion_step(W, G, M, lr=1e-4)
    _np.testing.assert_allclose(_np.abs(W2 - W), 1e-4, rtol=1e-9)
    _np.testing.assert_allclose(M2, 0.99 * M + 0.01 * G, atol=1e-12)
    # M = 1, G = -20: c = 0.9 - 2 = -1.1 (step up), but M_new = 0.99 - 0.2 = 0.79 > 0
    W2, M2 = lion_step(_np.array([0.0]), _np.array([-20.0]), _np.array([1.0]), lr=0.1)
    assert abs(W2[0] - 0.1) < 1e-12, f"w should go up by lr (sign of c = 0.9·M + 0.1·G), got {W2[0]}"
    assert abs(M2[0] - 0.79) < 1e-12, f"M_new = 0.99·M + 0.01·G = 0.79, got {M2[0]}"


def test_lion_wd():
    "Lion weight decay: W −= lr·(sign(c) + wd·W)"
    W, G, M = _np.array([2.0, -2.0]), _np.array([1.0, 1.0]), _np.array([0.0, 0.0])
    W2, _ = lion_step(W, G, M, lr=0.01, wd=0.5)
    _np.testing.assert_allclose(W2, [2 - 0.01 * (1 + 1.0), -2 - 0.01 * (1 - 1.0)], atol=1e-12)


def test_e4m3_values():
    "E4M3 by hand: 0.1→0.1015625, 1.07→1.125, −3.3→−3.25, 500→448, 464→448 (tie to even), 2⁻¹⁰→0, 0.0029→2⁻⁹"
    cases = [(0.1, 0.1015625), (1.07, 1.125), (-3.3, -3.25), (0.017, 0.017578125), (500.0, 448.0), (1e6, 448.0),
             (464.0, 448.0), (2.0 ** -9, 2.0 ** -9), (2.0 ** -10, 0.0), (0.0029, 2.0 ** -9), (3e-4, 0.0), (0.0, 0.0)]
    x = _np.array([c[0] for c in cases])
    got = _np.asarray(quantize_e4m3(x), dtype=float)
    assert got.shape == x.shape, "keep the shape"
    for (xi, want), gi in zip(cases, got):
        assert gi == want, f"E4M3({xi}) should be {want}, got {gi}"


def test_e4m3_grid():
    "E4M3 has exactly 127 non-negative values up to 448 (0, 7 subnormals, 119 normals) and rounding twice changes nothing"
    q = _np.asarray(quantize_e4m3(_np.linspace(0, 460, 400001)), dtype=float)
    n = len(_np.unique(q))
    assert n == 127, f"found {n} distinct values"
    _np.testing.assert_array_equal(quantize_e4m3(q), q)


def test_blockwise_scales():
    "block scales are powers of two with 224 < block max / scale ≤ 448; an all-zero block gets scale 1"
    x = _rng.normal(0, 1, 96) * _np.repeat([1e-4, 3.0, 1e3], 32)
    x[64:96] = 0.0
    deq, s = quantize_blockwise(x, block=32)
    s = _np.asarray(s, dtype=float)
    assert s.shape == (3,), f"one scale per block, got shape {s.shape}"
    assert _np.all(_np.log2(s) == _np.round(_np.log2(s))), f"not powers of two: {s}"
    r = _np.abs(x[:64]).reshape(2, 32).max(axis=1) / s[:2]
    assert _np.all((r > 224) & (r <= 448)), f"block max / scale = {r}"
    assert s[2] == 1.0 and _np.all(deq[64:] == 0), "all-zero block: scale 1, values 0"


def test_blockwise_beats_tensor():
    "one huge outlier: with a per-tensor scale most values flush to 0; blocks of 32 keep them (median error < 5%)"
    x = _np.exp(_rng.normal(0, 1.5, 256)) * _rng.choice([-1, 1], 256)
    x[5] = 1e6
    s = 448 / _np.abs(x).max()
    per_tensor = quantize_e4m3(x * s) / s
    blocks, _ = quantize_blockwise(x, block=32)
    rest = _np.arange(256) != 5
    med = lambda y: _np.median(_np.abs(y - x)[rest] / _np.abs(x)[rest])
    assert med(per_tensor) > 0.5, f"per-tensor median error {med(per_tensor):.3f} (reference check)"
    assert med(blocks) < 0.05, f"blockwise median error {med(blocks):.4f} should be a few percent"


def test_blockwise_fp4():
    "FP4 (E2M1) block of 4 by hand: [0.1, 0.2, 0.3, 0.6] → scale 1/8 → [0.125, 0.1875, 0.25, 0.5]"
    deq, s = quantize_blockwise(_np.array([0.1, 0.2, 0.3, 0.6]), block=4, fmt="e2m1")
    _np.testing.assert_allclose(_np.asarray(s, dtype=float), [0.125])
    _np.testing.assert_allclose(deq, [0.125, 0.1875, 0.25, 0.5])


def test_no_inplace():
    "all functions return new arrays and leave their inputs unchanged"
    W = _rng.normal(0, 1, (4, 3)); G = _rng.normal(0, 1, (4, 3)); M = _rng.normal(0, 1, (4, 3)); x = _rng.normal(0, 1, 64)
    keep = [a.copy() for a in (W, G, M, x)]
    newton_schulz(G); muon_step(W, G, M, lr=0.02); lion_step(W, G, M, lr=1e-4, wd=0.1)
    quantize_e4m3(x); quantize_blockwise(x)
    for a, k, n in zip((W, G, M, x), keep, ("W", "G", "M", "x")):
        _np.testing.assert_array_equal(a, k, err_msg=f"{n} was modified in place")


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
