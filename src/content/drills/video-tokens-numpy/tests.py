# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _raises(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what}: expected ValueError")


def _ref_unpatchify(tokens, T, H, W, C, pt, ph, pw):
    # plain loops: put every token's (pt, ph, pw, C) block back where it came from
    out = _np.zeros((T, H, W, C))
    i = 0
    for a in range(T // pt):
        for b in range(H // ph):
            for c in range(W // pw):
                out[a * pt:(a + 1) * pt, b * ph:(b + 1) * ph, c * pw:(c + 1) * pw] = tokens[i].reshape(pt, ph, pw, C)
                i += 1
    return out


def _moving_square(T=6, H=8, W=12, dy=0, dx=1):
    v = _np.zeros((T, H, W))
    for t in range(T):
        y, x = 2 + dy * t, 2 + dx * t
        v[t, y:y + 3, x:x + 3] = 1.0
    return v


def test_latent_frames():
    "latent_frames: 81 → 21, 129 → 33, LTX's 121 frames at 8× → 16, one frame → 1"
    for args, want in [((81, 4), 21), ((129, 4), 33), ((121, 8), 16), ((1, 4), 1), ((7, 1), 7)]:
        got = latent_frames(*args)
        assert got == want, f"latent_frames{args} = {got}, expected {want}"


def test_latent_frames_errors():
    "latent_frames raises ValueError for 80 frames and for 0 frames"
    _raises(lambda: latent_frames(80, 4), "80 frames at 4x")
    _raises(lambda: latent_frames(0, 4), "0 frames")
    _raises(lambda: latent_frames(120, 8), "120 frames at 8x")


def test_patchify_hand():
    "spacetime_patchify on tiny latents: tokens in (t, h, w) order, features in (pt, ph, pw, C) order"
    lat = _np.arange(8, dtype=float).reshape(2, 2, 2, 1)
    got = _np.asarray(spacetime_patchify(lat, 1, 2, 2))
    assert got.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]], f"1 × 2 × 2 patches: got {got.tolist()}"
    lat = _np.arange(4, dtype=float).reshape(2, 1, 2, 1)
    got = _np.asarray(spacetime_patchify(lat, 2, 1, 1))
    assert got.tolist() == [[0, 2], [1, 3]], f"2 × 1 × 1 patches (time inside the token): got {got.tolist()}"
    lat = _np.arange(8, dtype=float).reshape(1, 2, 2, 2)
    got = _np.asarray(spacetime_patchify(lat, 1, 1, 2))
    assert got.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]], f"1 × 1 × 2 patches with 2 channels: got {got.tolist()}"


def test_patchify_hunyuan():
    "HunyuanVideo, 129 frames at 720 × 1280: 33 latent frames of 90 × 160 → 118,800 tokens"
    T = latent_frames(129, 4)
    lat = _np.zeros((T, 720 // 8, 1280 // 8, 1))
    got = _np.asarray(spacetime_patchify(lat, 1, 2, 2))
    assert got.shape == (118_800, 4), f"shape {got.shape}, expected (118800, 4)"


def test_patchify_inverse():
    "spacetime_patchify can be undone exactly: random (4, 6, 8, 3) latent with 2 × 2 × 2 patches"
    lat = _rng.normal(size=(4, 6, 8, 3))
    tok = _np.asarray(spacetime_patchify(lat, 2, 2, 2))
    assert tok.shape == (24, 24), f"shape {tok.shape}, expected (24, 24)"
    _np.testing.assert_allclose(_ref_unpatchify(tok, 4, 6, 8, 3, 2, 2, 2), lat)


def test_patchify_errors():
    "spacetime_patchify raises ValueError when a side does not divide by its patch size"
    _raises(lambda: spacetime_patchify(_np.zeros((3, 4, 4, 1)), 2, 2, 2), "T = 3, pt = 2")
    _raises(lambda: spacetime_patchify(_np.zeros((2, 5, 4, 1)), 1, 2, 2), "H = 5, ph = 2")


def test_attention_pairs_hand():
    "attention_pairs on small grids: full, factorised and window counts by hand"
    assert attention_pairs(2, 1, 2, "full") == 16, "2 × 1 × 2 full: (4 tokens)² = 16"
    assert attention_pairs(3, 2, 2, "full") == 144, "3 × 2 × 2 full: 12² = 144"
    assert attention_pairs(3, 2, 2, "factorised") == 84, "3 × 2 × 2 factorised: 3·4² + 4·3² = 84"
    assert attention_pairs(3, 2, 2, "window", w=1) == 112, "3 × 2 × 2 window w = 1: 4² · (2 + 3 + 2) = 112"
    assert attention_pairs(3, 2, 2, "window", w=0) == 48, "window w = 0 is spatial only: 3 · 4² = 48"
    assert attention_pairs(3, 2, 2, "window", w=5) == 144, "a window wider than the clip equals full attention"


def test_attention_pairs_hunyuan():
    "HunyuanVideo's 33 × 45 × 80 tokens: full attention is about 33× the factorised count"
    full = attention_pairs(33, 45, 80, "full")
    fact = attention_pairs(33, 45, 80, "factorised")
    assert full == 118_800 ** 2, f"full = {full}, expected {118_800 ** 2}"
    assert fact == 33 * 3600 ** 2 + 3600 * 33 ** 2, f"factorised = {fact}"
    assert 32 < full / fact < 34, f"ratio {full / fact:.1f}, expected about 33"


def test_attention_pairs_errors():
    "attention_pairs raises ValueError for an unknown mode"
    _raises(lambda: attention_pairs(2, 2, 2, "sparse"), "mode 'sparse'")


def test_flicker():
    "temporal_flicker: 0 for a static video; frames 0, 1, 3 give (1 + 2) / 2 = 1.5"
    still = _np.repeat(_rng.normal(size=(1, 5, 7)), 6, axis=0)
    got = temporal_flicker(still)
    assert abs(got) < 1e-12, f"static video: {got}, expected 0"
    v = _np.stack([_np.zeros((2, 2)), _np.ones((2, 2)), 3 * _np.ones((2, 2))])
    got = temporal_flicker(v)
    assert abs(got - 1.5) < 1e-12, f"got {got}, expected 1.5"
    got = temporal_flicker(_np.stack([_np.zeros((2, 2, 3)), _np.ones((2, 2, 3))]))
    assert abs(got - 1.0) < 1e-12, f"colour frames: got {got}, expected 1.0"
    _raises(lambda: temporal_flicker(_np.zeros((1, 4, 4))), "one frame")


def test_warp_error_hand():
    "warp_error: a 1 × 3 dot moving right gives 0 with flow (0, 1) and 2/3 with flow (0, 0)"
    v = _np.array([[[1.0, 0, 0]], [[0, 1.0, 0]]])
    got = warp_error(v, [[0, 1]])
    assert abs(got) < 1e-12, f"right flow: {got}, expected 0"
    got = warp_error(v, [[0, 0]])
    assert abs(got - 2 / 3) < 1e-12, f"zero flow: {got}, expected 2/3"


def test_warp_error_motion():
    "warp_error is 0 for a square moving with the given flow (right or down) while flicker is not"
    right = _moving_square(dx=1, dy=0)
    assert warp_error(right, [[0, 1]] * 5) < 1e-12, "square moving right, flow (0, 1)"
    assert temporal_flicker(right) > 0.05, "the moving square must flicker by the simple metric"
    down = _moving_square(dx=0, dy=1)
    assert warp_error(down, [[1, 0]] * 5) < 1e-12, "square moving down, flow (1, 0)"
    assert warp_error(down, [[0, 1]] * 5) > 0.05, "wrong flow must give an error"
    left = right[::-1]
    assert warp_error(left, [[0, -1]] * 5) < 1e-12, "square moving left, flow (0, -1)"


def test_warp_error_errors():
    "warp_error raises ValueError for a flow of the wrong shape or a shift with no overlap"
    v = _np.zeros((3, 4, 4))
    _raises(lambda: warp_error(v, [[0, 1]]), "2 pairs, 1 flow")
    _raises(lambda: warp_error(v, [[0, 4], [0, 0]]), "shift of 4 in a width of 4")


def test_chunk_schedule():
    "chunk_schedule(10, 4, 2) → (0, 4), (2, 8), (6, 10); no context → back-to-back chunks"
    got = [tuple(x) for x in chunk_schedule(10, 4, 2)]
    assert got == [(0, 4), (2, 8), (6, 10)], f"got {got}"
    got = [tuple(x) for x in chunk_schedule(10, 4, 0)]
    assert got == [(0, 4), (4, 8), (8, 10)], f"context 0: got {got}"
    got = [tuple(x) for x in chunk_schedule(21, 3, 6)]
    assert len(got) == 7 and got[-1] == (12, 21), f"21 frames, chunk 3, context 6: got {got}"


def test_chunk_schedule_edges():
    "chunk_schedule edge cases: nothing to make, one chunk bigger than the video, a huge context, bad inputs"
    assert list(chunk_schedule(0, 3, 1)) == [], "total 0 → []"
    assert [tuple(x) for x in chunk_schedule(5, 10, 3)] == [(0, 5)], "chunk larger than the video"
    assert [tuple(x) for x in chunk_schedule(6, 3, 100)] == [(0, 3), (0, 6)], "context larger than the past"
    _raises(lambda: chunk_schedule(10, 0, 1), "chunk 0")
    _raises(lambda: chunk_schedule(10, 2, -1), "context -1")
    _raises(lambda: chunk_schedule(-1, 2, 1), "total -1")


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
