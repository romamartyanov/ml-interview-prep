# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _blocks(cache, sid):
    return list(cache.block_tables.get(sid, []))


def test_allocator():
    "BlockAllocator: distinct ids, num_free, MemoryError when empty, freed id is reused"
    a = BlockAllocator(4)
    got = [a.allocate() for _ in range(4)]
    assert sorted(got) == [0, 1, 2, 3], f"allocated {got}, expected the 4 distinct ids 0..3"
    assert a.num_free() == 0, f"num_free() = {a.num_free()}, expected 0"
    try:
        a.allocate()
        raise AssertionError("allocate() on an empty pool should raise MemoryError")
    except MemoryError:
        pass
    a.free(got[2])
    assert a.num_free() == 1, f"num_free() = {a.num_free()} after one free, expected 1"
    assert a.allocate() == got[2], "after freeing a block, allocate() should hand it out again"


def test_single_sequence():
    "append_token + gather on one sequence match a contiguous reference"
    c = PagedKVCache(num_blocks=8, block_size=8, d=4)
    K = _rng.normal(size=(37, 4)); V = _rng.normal(size=(37, 4))
    for t in range(37):
        c.append_token("a", K[t], V[t])
    k, v = c.gather("a")
    assert _np.shape(k) == (37, 4) and _np.shape(v) == (37, 4), f"gather shapes {_np.shape(k)}, {_np.shape(v)}, expected (37, 4)"
    _np.testing.assert_allclose(k, K)
    _np.testing.assert_allclose(v, V)


def test_interleaved_reference():
    "many sequences appended in random order: each gather equals its own reference"
    c = PagedKVCache(num_blocks=40, block_size=4, d=3)
    ref = {s: ([], []) for s in range(5)}
    for _ in range(120):
        s = int(_rng.integers(0, 5))
        k, v = _rng.normal(size=3), _rng.normal(size=3)
        c.append_token(s, k, v)
        ref[s][0].append(k); ref[s][1].append(v)
    used = []
    for s, (ks, vs) in ref.items():
        k, v = c.gather(s)
        _np.testing.assert_allclose(k, _np.array(ks), err_msg=f"K of sequence {s}")
        _np.testing.assert_allclose(v, _np.array(vs), err_msg=f"V of sequence {s}")
        used += _blocks(c, s)
    assert len(used) == len(set(used)), "two sequences share a physical block"


def test_new_block_only_when_full():
    "a new block is taken only when the last one is full: blocks = ceil(len / block_size)"
    c = PagedKVCache(num_blocks=10, block_size=4, d=2)
    for n in range(1, 18):
        c.append_token("x", _np.ones(2) * n, -_np.ones(2) * n)
        want = _math.ceil(n / 4)
        assert len(_blocks(c, "x")) == want, f"after {n} tokens: {len(_blocks(c, 'x'))} blocks, expected {want}"
        assert c.allocator.num_free() == 10 - want, f"after {n} tokens: {c.allocator.num_free()} free blocks, expected {10 - want}"


def test_free_and_reuse():
    "free(seq) returns its blocks; a new sequence reuses them; other sequences are untouched"
    c = PagedKVCache(num_blocks=6, block_size=4, d=2)
    KB = _rng.normal(size=(12, 2))
    for t in range(12):
        c.append_token("A", _np.full(2, t), _np.full(2, -t))
        c.append_token("B", KB[t], -KB[t])
    a_blocks = set(_blocks(c, "A"))
    assert c.allocator.num_free() == 0, "pool should be full"
    c.free("A")
    assert c.allocator.num_free() == 3, f"after free('A'): {c.allocator.num_free()} free blocks, expected 3"
    assert "A" not in c.block_tables, "free('A') should remove its block table"
    KC = _rng.normal(size=(10, 2))
    for t in range(10):
        c.append_token("C", KC[t], KC[t] * 2)
    assert set(_blocks(c, "C")) <= a_blocks, "C should get the blocks A gave back"
    _np.testing.assert_allclose(c.gather("C")[0], KC)
    _np.testing.assert_allclose(c.gather("C")[1], KC * 2)
    _np.testing.assert_allclose(c.gather("B")[0], KB, err_msg="B changed after A was freed and C was written")


def test_out_of_memory():
    "MemoryError when no block is free; the cache is unchanged and works again after a free"
    c = PagedKVCache(num_blocks=2, block_size=4, d=2)
    for t in range(8):
        c.append_token("s", _np.full(2, t), _np.full(2, t))
    try:
        c.append_token("s", _np.full(2, 99), _np.full(2, 99))
        raise AssertionError("9th token with 2 blocks of 4 should raise MemoryError")
    except MemoryError:
        pass
    try:
        c.append_token("new", _np.zeros(2), _np.zeros(2))
        raise AssertionError("a new sequence with no free block should raise MemoryError")
    except MemoryError:
        pass
    k, _ = c.gather("s")
    assert _np.shape(k) == (8, 2), f"after the failed append gather gives {_np.shape(k)}, expected (8, 2)"
    _np.testing.assert_allclose(k[:, 0], _np.arange(8))
    assert len(_blocks(c, "s")) == 2, "failed append must not change the block table"
    assert "new" not in c.block_tables or len(_blocks(c, "new")) == 0, "failed append left blocks for 'new'"
    c.free("s")
    c.append_token("new", _np.ones(2), _np.ones(2))
    _np.testing.assert_allclose(c.gather("new")[0], [[1, 1]])


def test_fragmentation_bound():
    "waste per sequence is at most block_size − 1 slots, for random lengths"
    for bs in (1, 3, 16):
        c = PagedKVCache(num_blocks=400, block_size=bs, d=2)
        lens = {s: int(_rng.integers(1, 60)) for s in range(6)}
        for s, n in lens.items():
            for _ in range(n):
                c.append_token(s, _np.zeros(2), _np.zeros(2))
        for s, n in lens.items():
            slots = len(_blocks(c, s)) * bs
            assert 0 <= slots - n <= bs - 1, f"block size {bs}, length {n}: {slots} slots allocated"


def test_waste_ratio():
    "waste_ratio: 0 when empty, 3/8 for 5 tokens in blocks of 4, back to 0 after free"
    c = PagedKVCache(num_blocks=8, block_size=4, d=2)
    assert c.waste_ratio() == 0.0, f"empty cache: waste_ratio() = {c.waste_ratio()}, expected 0.0"
    for _ in range(5):
        c.append_token("a", _np.zeros(2), _np.zeros(2))
    assert abs(c.waste_ratio() - 3 / 8) < 1e-12, f"5 tokens in 2 blocks of 4: got {c.waste_ratio()}, expected 0.375"
    for _ in range(4):
        c.append_token("b", _np.zeros(2), _np.zeros(2))
    assert abs(c.waste_ratio() - 3 / 12) < 1e-12, f"adding a full block: got {c.waste_ratio()}, expected 0.25"
    c.free("a"); c.free("b")
    assert c.waste_ratio() == 0.0, f"after freeing everything: {c.waste_ratio()}, expected 0.0"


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
