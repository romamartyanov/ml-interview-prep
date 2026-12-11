# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _p2(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _ref_conv(x, w, b, stride, padding, dilation):
    # plain loops over every output value and every kernel weight
    (sh, sw), (ph, pw), (dh, dw) = _p2(stride), _p2(padding), _p2(dilation)
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    Ho = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    Wo = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = _np.zeros((N, O, Ho, Wo))
    for n in range(N):
        for o in range(O):
            for i in range(Ho):
                for j in range(Wo):
                    acc = 0.0 if b is None else float(b[o])
                    for c in range(C):
                        for u in range(kh):
                            for v in range(kw):
                                r, q = i * sh + u * dh - ph, j * sw + v * dw - pw
                                if 0 <= r < H and 0 <= q < W:
                                    acc += w[o, c, u, v] * x[n, c, r, q]
                    out[n, o, i, j] = acc
    return out


def _count(n, k, s, p, d):
    span, c, start = d * (k - 1) + 1, 0, 0
    while start + span <= n + 2 * p:
        c, start = c + 1, start + s
    return c


def _ref_rf(layers, n0=400):
    # brute force: trace which input positions the middle output position depends on (same-style padding)
    lens = [n0]
    for k, s, d in layers:
        p = d * (k - 1) // 2
        lens.append(_count(lens[-1], k, s, p, d))
    cur = {lens[-1] // 2}
    for (k, s, d), n_in in zip(reversed(layers), reversed(lens[:-1])):
        p = d * (k - 1) // 2
        cur = {o * s - p + t * d for o in cur for t in range(k)}
        cur = {i for i in cur if 0 <= i < n_in}
    return max(cur) - min(cur) + 1


def _check(got, want, what):
    got = _np.asarray(got)
    assert got.shape == want.shape, f"{what}: shape {got.shape}, expected {want.shape}"
    _np.testing.assert_allclose(got, want, atol=1e-9, err_msg=what)


def test_output_size_examples():
    "conv2d_output_size matches the worked examples (5, 4, 2, 3, 112)"
    cases = [((7, 3, 1, 0, 1), 5), ((7, 3, 2, 1, 1), 4), ((7, 3, 3, 0, 1), 2), ((7, 3, 1, 0, 2), 3), ((224, 7, 2, 3, 1), 112)]
    for args, want in cases:
        got = conv2d_output_size(*args)
        assert got == want, f"conv2d_output_size{args} = {got}, expected {want}"
        assert isinstance(got, (int, _np.integer)), f"conv2d_output_size{args} returned {type(got).__name__}, expected int"
    assert conv2d_output_size(7, 3) == 5, "defaults should be s=1, p=0, d=1"


def test_output_size_counts():
    "conv2d_output_size equals counting window positions, for many n, k, s, p, d"
    for n in range(3, 13):
        for k in (1, 2, 3, 5):
            for s in (1, 2, 3):
                for p in (0, 1, 2):
                    for d in (1, 2):
                        if d * (k - 1) + 1 > n + 2 * p:
                            continue
                        got, want = conv2d_output_size(n, k, s, p, d), _count(n, k, s, p, d)
                        assert got == want, f"n={n} k={k} s={s} p={p} d={d}: got {got}, expected {want}"


def test_conv_hand_example():
    "conv2d on a 4×4 example: cross-correlation, the kernel is not flipped"
    x = _np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 0, 1, 0], [1, 1, 0, 2]], dtype=float)[None, None]
    w = _np.array([[1, 0], [0, -1]], dtype=float)[None, None]
    _check(conv2d(x, w), _np.array([[[[0, -1, -1], [0, 0, 3], [1, 0, -1]]]], dtype=float), "stride 1")
    _check(conv2d(x, w, stride=2), _np.array([[[[0, -1], [1, -1]]]], dtype=float), "stride 2")


def test_conv_shape():
    "conv2d output shape (N, C_out, H_out, W_out) for a non-square input"
    x = _rng.normal(size=(2, 3, 9, 8))
    w = _rng.normal(size=(5, 3, 3, 3))
    got = _np.asarray(conv2d(x, w, stride=2, padding=1))
    assert got.shape == (2, 5, 5, 4), f"shape {got.shape}, expected (2, 5, 5, 4)"


def test_conv_reference_basic():
    "conv2d matches a loop reference: stride 1, no padding, with bias"
    x = _rng.normal(size=(2, 3, 6, 7))
    w = _rng.normal(size=(4, 3, 3, 3))
    b = _rng.normal(size=4)
    _check(conv2d(x, w, b), _ref_conv(x, w, b, 1, 0, 1), "basic")


def test_conv_combos():
    "conv2d matches the reference for stride / padding / dilation combinations"
    x = _rng.normal(size=(2, 2, 9, 8))
    for s, p, d in [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2), (3, 0, 1), (2, 0, 3)]:
        w = _rng.normal(size=(3, 2, 3, 3))
        b = _rng.normal(size=3)
        _check(conv2d(x, w, b, stride=s, padding=p, dilation=d), _ref_conv(x, w, b, s, p, d), f"stride={s} padding={p} dilation={d}")


def test_conv_pairs_and_rect_kernel():
    "conv2d with a 2×3 kernel and (h, w) pairs for stride, padding and dilation"
    x = _rng.normal(size=(1, 3, 8, 10))
    w = _rng.normal(size=(2, 3, 2, 3))
    got = conv2d(x, w, None, stride=(1, 2), padding=(2, 1), dilation=(2, 1))
    _check(got, _ref_conv(x, w, None, (1, 2), (2, 1), (2, 1)), "pairs")


def test_conv_1x1_is_matmul():
    "a 1×1 conv equals a matrix multiply over channels at every pixel"
    x = _rng.normal(size=(2, 5, 4, 3))
    w = _rng.normal(size=(7, 5, 1, 1))
    want = (x.transpose(0, 2, 3, 1) @ w[:, :, 0, 0].T).transpose(0, 3, 1, 2)
    _check(conv2d(x, w), want, "1x1")


def test_conv_bias():
    "bias is added once per output channel; b=None means no bias"
    x = _rng.normal(size=(1, 2, 5, 5))
    w = _rng.normal(size=(3, 2, 3, 3))
    b = _np.array([1.0, -2.0, 0.5])
    no_b = _np.asarray(conv2d(x, w))
    with_b = _np.asarray(conv2d(x, w, b))
    _check(with_b - no_b, _np.broadcast_to(b[None, :, None, None], no_b.shape), "bias difference")


def test_receptive_field_examples():
    "receptive_field: 2×(3×3) → 5, ResNet stem → 11, dilations 1-2-4 → 15, no layers → 1"
    cases = [([(3, 1, 1), (3, 1, 1)], 5), ([(7, 2, 1), (3, 2, 1)], 11), ([(3, 1, 1), (3, 1, 2), (3, 1, 4)], 15),
             ([(3, 2, 1), (3, 1, 1), (3, 1, 1)], 11), ([], 1)]
    for layers, want in cases:
        got = receptive_field(layers)
        assert got == want, f"receptive_field({layers}) = {got}, expected {want}"


def test_receptive_field_trace():
    "receptive_field matches brute-force tracing on random stacks"
    for _ in range(40):
        layers = [(int(_rng.choice([1, 3, 5])), int(_rng.integers(1, 3)), int(_rng.choice([1, 2]))) for _ in range(int(_rng.integers(1, 5)))]
        got, want = receptive_field(layers), _ref_rf(layers)
        assert got == want, f"{layers}: got {got}, expected {want}"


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
