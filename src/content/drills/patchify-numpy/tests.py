# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_patchify(img, p):
    # plain loops: raster order over the grid, (p, p, C) order inside a patch
    h, w, c = img.shape
    out = []
    for r in range(h // p):
        for q in range(w // p):
            out.append([img[r * p + i, q * p + j, ch] for i in range(p) for j in range(p) for ch in range(c)])
    return _np.array(out, dtype=img.dtype)


def _ref_conv(img, weight, bias, p):
    # Conv2d with kernel = stride = p, no padding; weight in PyTorch layout (D, C, p, p); output (gh, gw, D)
    h, w, c = img.shape
    d = weight.shape[0]
    out = _np.zeros((h // p, w // p, d))
    for r in range(h // p):
        for q in range(w // p):
            win = img[r * p:(r + 1) * p, q * p:(q + 1) * p, :]          # (p, p, C)
            for o in range(d):
                out[r, q, o] = _np.sum(weight[o].transpose(1, 2, 0) * win) + bias[o]
    return out


def _raises(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what}: expected ValueError")


def test_patchify_shape():
    "patchify: (224, 224, 3) with p = 16 gives (196, 768); non-square images work"
    got = patchify(_np.zeros((224, 224, 3)), 16)
    assert _np.shape(got) == (196, 768), f"shape {_np.shape(got)}, expected (196, 768)"
    got = patchify(_np.zeros((32, 48, 3)), 16)
    assert _np.shape(got) == (6, 768), f"32 x 48 image: shape {_np.shape(got)}, expected (6, 768)"


def test_patchify_order():
    "patches come in raster order, each flattened as (p, p, C)"
    h, w, c, p = 4, 6, 3, 2
    img = _np.arange(h * w * c).reshape(h, w, c)
    got = _np.asarray(patchify(img, p))
    want0 = [img[0, 0, 0], img[0, 0, 1], img[0, 0, 2], img[0, 1, 0], img[0, 1, 1], img[0, 1, 2],
             img[1, 0, 0], img[1, 0, 1], img[1, 0, 2], img[1, 1, 0], img[1, 1, 1], img[1, 1, 2]]
    assert got[0].tolist() == want0, f"patch 0 is {got[0].tolist()}, expected {want0}"
    assert got[1][0] == img[0, 2, 0], "patch 1 should be the next patch to the right (starts at x = 2)"
    assert got[3][0] == img[2, 0, 0], "patch 3 should start the second row of patches (y = 2)"


def test_patchify_reference():
    "patchify matches a loop reference on a random image"
    img = _rng.normal(size=(24, 40, 3))
    _np.testing.assert_allclose(patchify(img, 8), _ref_patchify(img, 8))
    one = _rng.normal(size=(9, 6, 1))
    _np.testing.assert_allclose(patchify(one, 3), _ref_patchify(one, 3))


def test_patchify_not_divisible():
    "patchify raises ValueError when H or W is not divisible by p"
    _raises(lambda: patchify(_np.zeros((30, 32, 3)), 16), "H = 30, p = 16")
    _raises(lambda: patchify(_np.zeros((32, 30, 3)), 16), "W = 30, p = 16")


def test_unpatchify_roundtrip():
    "unpatchify(patchify(x)) == x exactly, and the other way round"
    img = _rng.normal(size=(16, 24, 3))
    back = unpatchify(patchify(img, 4), 16, 24, 4, 3)
    assert _np.shape(back) == (16, 24, 3), f"shape {_np.shape(back)}, expected (16, 24, 3)"
    assert _np.array_equal(back, img), "round trip changed the image"
    pt = _rng.normal(size=(6, 4 * 4 * 2))
    assert _np.array_equal(patchify(unpatchify(pt, 8, 12, 4, 2), 4), pt), "patchify(unpatchify(x)) != x"


def test_num_tokens():
    "num_tokens: 224/16 -> 197 with [CLS], 196 without; 384/16 -> 577; raises when not divisible"
    cases = [((224, 224, 16), 197), ((384, 384, 16), 577), ((224, 224, 14), 257), ((224, 448, 16), 393)]
    for args, want in cases:
        got = num_tokens(*args)
        assert got == want, f"num_tokens{args} = {got}, expected {want}"
    assert num_tokens(224, 224, 16, cls=False) == 196, "cls=False should give 196"
    _raises(lambda: num_tokens(384, 384, 14), "384 / 14")


def test_embed_patches():
    "embed_patches: (N, D) = patchify(img) @ W + b"
    img = _rng.normal(size=(16, 16, 3))
    W = _rng.normal(size=(4 * 4 * 3, 5))
    b = _rng.normal(size=5)
    got = embed_patches(img, 4, W, b)
    assert _np.shape(got) == (16, 5), f"shape {_np.shape(got)}, expected (16, 5)"
    _np.testing.assert_allclose(got, _ref_patchify(img, 4) @ W + b, atol=1e-10)


def test_conv_equivalence():
    "embed_patches equals a stride-p convolution with the reshaped conv weights"
    p, c, d = 4, 3, 6
    img = _rng.normal(size=(12, 16, c))
    weight = _rng.normal(size=(d, c, p, p))                       # PyTorch Conv2d layout (D, C, p, p)
    bias = _rng.normal(size=d)
    W = weight.transpose(2, 3, 1, 0).reshape(p * p * c, d)        # -> (p, p, C, D) -> (p*p*C, D)
    got = _np.asarray(embed_patches(img, p, W, bias)).reshape(3, 4, d)
    _np.testing.assert_allclose(got, _ref_conv(img, weight, bias, p), atol=1e-10)


def test_sincos_shape():
    "sincos_2d: shape (grid_h * grid_w, dim); ValueError when dim % 4 != 0"
    got = sincos_2d(14, 14, 768)
    assert _np.shape(got) == (196, 768), f"shape {_np.shape(got)}, expected (196, 768)"
    assert _np.shape(sincos_2d(3, 5, 8)) == (15, 8), "non-square grid should give (15, 8)"
    _raises(lambda: sincos_2d(2, 2, 6), "dim = 6")


def test_sincos_layout():
    "sincos_2d follows the layout [sin y·w, cos y·w, sin x·w, cos x·w] in raster order"
    got = _np.asarray(sincos_2d(1, 2, 4))
    want = [[0, 1, 0, 1], [0, 1, _np.sin(1), _np.cos(1)]]
    _np.testing.assert_allclose(got, want, atol=1e-12)
    gh, gw, dim = 3, 4, 16
    q = dim // 4
    w = 1.0 / 10000 ** (_np.arange(q) / q)
    e = _np.asarray(sincos_2d(gh, gw, dim))
    n = 2 * gw + 3                                                 # row 2, column 3
    want = _np.concatenate([_np.sin(2 * w), _np.cos(2 * w), _np.sin(3 * w), _np.cos(3 * w)])
    _np.testing.assert_allclose(e[n], want, atol=1e-12)


def test_sincos_similarity():
    "every embedding has norm sqrt(dim/2); each patch is most similar to itself"
    e = _np.asarray(sincos_2d(8, 8, 64))
    _np.testing.assert_allclose(_np.linalg.norm(e, axis=1), _np.sqrt(32), atol=1e-9)
    sim = (e @ e.T) / 32
    assert (_np.argmax(sim, axis=1) == _np.arange(64)).all(), "a patch should be most similar to itself"
    assert sim[0, 1] > sim[0, 7], "a neighbour should be more similar than a far patch"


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
