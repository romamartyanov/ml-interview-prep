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


def _ref_merge(feats, gh, gw):
    # plain loops: for each 2 x 2 block in raster order, concatenate TL, TR, BL, BR
    out = []
    for r in range(0, gh, 2):
        for c in range(0, gw, 2):
            out.append(_np.concatenate([feats[r * gw + c], feats[r * gw + c + 1],
                                        feats[(r + 1) * gw + c], feats[(r + 1) * gw + c + 1]]))
    return _np.array(out)


def test_smart_resize_round():
    "smart_resize rounds each side to the nearest multiple of 28 (A4 1754 × 1240 → 1764 × 1232)"
    big = 16384 * 28 * 28
    got = tuple(smart_resize(1754, 1240, max_pixels=big))
    assert got == (1764, 1232), f"smart_resize(1754, 1240) = {got}, expected (1764, 1232)"
    got = tuple(smart_resize(224, 224))
    assert got == (224, 224), f"224 × 224 = {got}, expected (224, 224)"
    got = tuple(smart_resize(1344, 1344, max_pixels=big))
    assert got == (1344, 1344), f"1344 × 1344 with a large max = {got}, expected (1344, 1344)"


def test_smart_resize_limits():
    "above max_pixels both sides shrink and round down; below min_pixels they grow and round up"
    cases = [((1344, 1344), (980, 980)), ((1754, 1240), (1176, 840)), ((1080, 1920), (728, 1316)), ((20, 30), (56, 84))]
    for args, want in cases:
        got = tuple(smart_resize(*args))
        assert got == want, f"smart_resize{args} = {got}, expected {want}"
        assert got[0] % 28 == 0 and got[1] % 28 == 0, f"{got}: sides must be multiples of 28"
    h, w = smart_resize(1754, 1240)
    assert h * w <= 28 * 28 * 1280, "the area must stay within max_pixels"


def test_count_tokens_fixed():
    "count_tokens: resize to 336 → 576 whatever the image; AnyRes 2 × 2 + global view → 2,880"
    for hw in [(336, 336), (1754, 1240), (100, 2000)]:
        got = count_tokens(*hw, "resize")
        assert got == 576, f"resize {hw} = {got}, expected 576"
    assert count_tokens(500, 500, "resize", size=224) == 256, "resize to 224 with p = 14 should give 256"
    assert count_tokens(1344, 1344, "anyres") == 2880, "2 × 2 tiles + global view should give 5 × 576 = 2,880"
    assert count_tokens(1344, 1344, "anyres", global_view=False) == 2304, "2 × 2 tiles without global view: 2,304"
    assert count_tokens(672, 1344, "anyres", grid=(1, 3)) == 2304, "1 × 3 tiles + global view: 4 × 576 = 2,304"
    assert count_tokens(336, 336, "anyres", grid=(1, 1)) == 576, "a single tile gets no extra global view"
    _raises(lambda: count_tokens(336, 336, "magic"), "unknown strategy")


def test_count_tokens_dynamic():
    "count_tokens dynamic: 224² → 64, 1344² → 2,304 (large max) or 1,225 (default), A4 → 1,260"
    big = 16384 * 28 * 28
    cases = [((224, 224, "dynamic"), {}, 64), ((1344, 1344, "dynamic"), {"max_pixels": big}, 2304),
             ((1344, 1344, "dynamic"), {}, 1225), ((1754, 1240, "dynamic"), {}, 1260),
             ((1754, 1240, "dynamic"), {"max_pixels": big}, 2772)]
    for args, kw, want in cases:
        got = count_tokens(*args, **kw)
        assert got == want, f"count_tokens{args} {kw} = {got}, expected {want}"


def test_merge_order():
    "merge_2x2 concatenates [top-left, top-right, bottom-left, bottom-right] and keeps raster order"
    feats = _np.arange(8).reshape(8, 1)                    # a 2 × 4 grid, D = 1
    got = _np.asarray(merge_2x2(feats, 2, 4))
    assert got.shape == (2, 4), f"shape {got.shape}, expected (2, 4)"
    assert got.tolist() == [[0, 1, 4, 5], [2, 3, 6, 7]], f"got {got.tolist()}, expected [[0, 1, 4, 5], [2, 3, 6, 7]]"
    g = _np.asarray(merge_2x2(_np.arange(16).reshape(16, 1), 4, 4))
    assert g[2].tolist() == [8, 9, 12, 13], f"block (1, 0) is {g[2].tolist()}, expected [8, 9, 12, 13]"


def test_merge_reference():
    "merge_2x2 matches a loop reference on random features (6 × 4 grid, D = 5)"
    feats = _rng.normal(size=(24, 5))
    got = _np.asarray(merge_2x2(feats, 6, 4))
    assert got.shape == (6, 20), f"shape {got.shape}, expected (6, 20)"
    _np.testing.assert_allclose(got, _ref_merge(feats, 6, 4))


def test_merge_errors():
    "merge_2x2 raises ValueError for an odd grid or a wrong number of rows"
    _raises(lambda: merge_2x2(_np.zeros((6, 2)), 3, 2), "gh = 3")
    _raises(lambda: merge_2x2(_np.zeros((6, 2)), 2, 3), "gw = 3")
    _raises(lambda: merge_2x2(_np.zeros((10, 2)), 2, 4), "10 rows for a 2 × 4 grid")


def test_build_sequence():
    "build_sequence puts each image's rows where its placeholder was; the mask marks them"
    d, img_id = 4, 9
    table = _rng.normal(size=(10, d))
    a, b = _rng.normal(size=(3, d)), _rng.normal(size=(2, d))
    ids = [1, img_id, 2, 3, img_id, 4]
    emb, mask = build_sequence(ids, table, [a, b], img_id)
    emb, mask = _np.asarray(emb), _np.asarray(mask)
    assert emb.shape == (9, d), f"shape {emb.shape}, expected (9, {d}): 6 ids - 2 placeholders + 3 + 2 rows"
    assert mask.tolist() == [False, True, True, True, False, False, True, True, False], f"mask {mask.tolist()}"
    _np.testing.assert_allclose(emb[1:4], a)
    _np.testing.assert_allclose(emb[6:8], b)
    _np.testing.assert_allclose(emb[[0, 4, 5, 8]], table[[1, 2, 3, 4]])


def test_build_sequence_errors():
    "build_sequence raises ValueError when placeholders and images do not match"
    table = _np.zeros((10, 4))
    _raises(lambda: build_sequence([1, 9, 2], table, [], 9), "1 placeholder, 0 images")
    _raises(lambda: build_sequence([1, 9, 9], table, [_np.zeros((2, 4))], 9), "2 placeholders, 1 image")
    _raises(lambda: build_sequence([1, 9], table, [_np.zeros((2, 3))], 9), "image width 3, text width 4")


def test_mrope_positions():
    "mrope_positions: 5 text + a 2 × 3 image + 2 text gives the ids from the page"
    got = _np.asarray(mrope_positions(5, 2, 3, 2))
    want = [[0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 8, 9],
            [0, 1, 2, 3, 4, 5, 5, 5, 6, 6, 6, 8, 9],
            [0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8, 9]]
    assert got.shape == (3, 13), f"shape {got.shape}, expected (3, 13)"
    assert got.tolist() == want, f"got {got.tolist()}, expected {want}"
    got = _np.asarray(mrope_positions(0, 3, 1, 1))
    assert got.tolist() == [[0, 0, 0, 3], [0, 1, 2, 3], [0, 0, 0, 3]], f"3 × 1 image first: got {got.tolist()}"


def test_kv_bytes():
    "kv_bytes: LLaVA-1.5-7B, one image → 288 MiB; Qwen2-VL-7B, 2,304 tokens → 126 MiB"
    got = kv_bytes(32, 32, 128, 576)
    assert got == 288 * 2 ** 20, f"Vicuna-7B, 576 tokens = {got}, expected {288 * 2 ** 20}"
    got = kv_bytes(28, 4, 128, 2304)
    assert got == 126 * 2 ** 20, f"Qwen2-VL-7B, 2,304 tokens = {got}, expected {126 * 2 ** 20}"
    assert kv_bytes(28, 4, 128, 1000, bytes_per_el=1) == 28_672_000, "fp8 halves the size"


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
