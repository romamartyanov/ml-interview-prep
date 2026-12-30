# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ranks(n, shape):
    return [_rng.normal(0, 1, shape) for _ in range(n)]


def _ring(grads):
    got = ring_all_reduce(grads)
    assert isinstance(got, tuple) and len(got) == 2, "ring_all_reduce should return (outputs, sent)"
    outs, sent = got
    assert len(outs) == len(grads), f"expected {len(grads)} outputs (one per rank), got {len(outs)}"
    sent = [int(s) for s in sent]
    assert len(sent) == len(grads), f"expected one sent count per rank, got {len(sent)}"
    return outs, sent


def test_ring_by_hand():
    "ring_all_reduce by hand: 3 ranks with [1,2,3], [10,20,30], [100,200,300] → every rank gets [111,222,333]; each sent 4 numbers"
    g = [_np.array([1.0, 2, 3]), _np.array([10.0, 20, 30]), _np.array([100.0, 200, 300])]
    outs, sent = _ring(g)
    for r, o in enumerate(outs):
        _np.testing.assert_allclose(o, [111, 222, 333], err_msg=f"rank {r}")
    assert sent == [4, 4, 4], f"sent {sent}: 2 reduce-scatter + 2 all-gather steps × 1 number each = 4 per rank"


def test_ring_sum():
    "ring_all_reduce = the elementwise sum on every rank, shape kept, for N = 1, 2, 3, 4, 7 and sizes not divisible by N"
    for n, shape in [(1, (5,)), (2, (7,)), (3, (4, 5)), (4, (3, 3)), (7, (2, 3, 4)), (4, (2,)), (7, (5,))]:
        g = _ranks(n, shape)
        outs, _ = _ring(g)
        want = _np.sum(g, axis=0)
        for r, o in enumerate(outs):
            assert _np.shape(o) == shape, f"N={n}: rank {r} output has shape {_np.shape(o)}, expected {shape}"
            _np.testing.assert_allclose(o, want, rtol=1e-12, atol=1e-12, err_msg=f"N={n}, shape {shape}, rank {r}")


def test_ring_traffic_divisible():
    "ring traffic: each rank sends exactly 2(N−1)/N × size numbers (size 12: N=2 → 12, N=3 → 16, N=4 → 18); N=1 sends 0"
    for n, want in [(1, 0), (2, 12), (3, 16), (4, 18), (6, 20)]:
        _, sent = _ring(_ranks(n, (3, 4)))
        assert sent == [want] * n, f"N={n}: sent {sent}, expected {want} per rank = 2·{n - 1}/{n}·12"


def test_ring_traffic_uneven():
    "ring traffic, uneven chunks (size 10, N=3, 4, 7): ranks send 2(N−1)·size in total, each rank within 2 of 2(N−1)/N × size"
    for n in (3, 4, 7):
        _, sent = _ring(_ranks(n, (10,)))
        ideal = 2 * (n - 1) / n * 10
        assert sum(sent) == 2 * (n - 1) * 10, f"N={n}: total sent {sum(sent)}, expected 2·(N−1)·size = {2 * (n - 1) * 10}"
        assert all(abs(s - ideal) < 2 for s in sent), f"N={n}: sent {sent}, each should be close to {ideal:.2f}"


def test_ring_not_naive():
    "ring beats the naive schemes: with N=8 no rank sends (N−1)·size (all-to-all) or carries everything (one 'server' rank)"
    size = 16
    _, sent = _ring(_ranks(8, (size,)))
    assert max(sent) <= 2 * 7 / 8 * size, f"sent {sent}: the busiest rank should send at most 2·7/8·16 = 28 numbers, not 7·16 = 112"
    assert min(sent) > 0, f"sent {sent}: every rank must take part in the ring"


def test_ring_identical_copies():
    "every rank holds a bit-identical result in its own array: no shared memory, inputs unchanged"
    for n in (3, 5):
        g = _ranks(n, (4, 6))
        keep = [a.copy() for a in g]
        outs, _ = _ring(g)
        for r in range(n):
            _np.testing.assert_array_equal(outs[r], outs[0], err_msg=f"rank {r} differs from rank 0: replicas would drift apart")
            _np.testing.assert_array_equal(g[r], keep[r], err_msg=f"input of rank {r} was modified in place")
            assert not any(_np.shares_memory(outs[r], a) for a in g), f"rank {r} output shares memory with an input"
            for q in range(r):
                assert not _np.shares_memory(outs[r], outs[q]), f"ranks {q} and {r} share one array: each GPU needs its own copy"


def test_reduce_scatter():
    "reduce_scatter: rank r gets the sum of chunk r (np.array_split order); size 10 over 4 ranks → shard sizes 3, 3, 2, 2"
    g = _ranks(4, (2, 5))
    shards = reduce_scatter(g)
    assert len(shards) == 4, f"expected 4 shards, got {len(shards)}"
    want = _np.array_split(_np.sum(g, axis=0).ravel(), 4)
    assert [_np.size(s) for s in shards] == [3, 3, 2, 2], f"shard sizes {[_np.size(s) for s in shards]}"
    for r in range(4):
        _np.testing.assert_allclose(_np.ravel(shards[r]), want[r], rtol=1e-12, atol=1e-12, err_msg=f"shard of rank {r}")


def test_all_gather():
    "all_gather: every rank gets the concatenation of all shards (sizes 3, 1, 2 → 6), each in its own array"
    shards = [_np.array([1.0, 2, 3]), _np.array([4.0]), _np.array([5.0, 6])]
    outs = all_gather(shards)
    assert len(outs) == 3, f"expected 3 outputs, got {len(outs)}"
    for r, o in enumerate(outs):
        _np.testing.assert_array_equal(_np.ravel(o), [1, 2, 3, 4, 5, 6], err_msg=f"rank {r}")
    assert not _np.shares_memory(outs[0], outs[1]), "ranks 0 and 1 share one array"


def test_rs_ag_is_all_reduce():
    "all_gather(reduce_scatter(g)) = ring_all_reduce(g) (flattened), for N = 2, 3, 5 and uneven sizes"
    for n, shape in [(2, (5,)), (3, (7,)), (5, (3, 4))]:
        g = _ranks(n, shape)
        full = all_gather(reduce_scatter(g))
        outs, _ = _ring(g)
        for r in range(n):
            _np.testing.assert_allclose(_np.ravel(full[r]), _np.ravel(outs[r]), rtol=1e-12, atol=1e-12, err_msg=f"N={n}, rank {r}")


def test_zero_7b():
    "ZeRO, 7B params on 8 GPUs: stage 0 (DDP) 112 GB, stage 1 38.5 GB, stage 2 26.25 GB, stage 3 14 GB per GPU"
    for stage, want in [(0, 112.0), (1, 38.5), (2, 26.25), (3, 14.0)]:
        got = zero_memory_gb(7e9, 8, stage)
        assert abs(got - want) < 1e-9, f"stage {stage}: {got} GB, expected {want}"


def test_zero_paper():
    "ZeRO paper example, 7.5B params on 64 GPUs: 120, 31.4, 16.6 and 1.88 GB (Figure 1, rounded)"
    got = [zero_memory_gb(7.5e9, 64, s) for s in range(4)]
    _np.testing.assert_allclose(got, [120.0, 31.40625, 16.640625, 1.875], rtol=1e-12)


def test_zero_scaling():
    "ZeRO scaling: 1 GPU → 16 B/param for every stage; stage 3 falls as 1/N; stages 1 and 2 never go below 4 and 2 B/param"
    for s in range(4):
        assert abs(zero_memory_gb(1e9, 1, s) - 16.0) < 1e-9, f"stage {s} on 1 GPU should be 16 GB for 1B params"
    for n in (2, 4, 16, 128):
        assert abs(zero_memory_gb(1e9, n, 3) - 16.0 / n) < 1e-9, f"stage 3 on {n} GPUs should be 16/{n} GB"
    assert 4.0 < zero_memory_gb(1e9, 10 ** 6, 1) < 4.001, "stage 1 keeps 4 B/param (weights + grads) on every GPU"
    assert 2.0 < zero_memory_gb(1e9, 10 ** 6, 2) < 2.001, "stage 2 keeps 2 B/param (weights) on every GPU"


def test_zero_invalid():
    "ZeRO: stage 4 or −1, or 0 GPUs, raise ValueError"
    for args in [(1e9, 8, 4), (1e9, 8, -1), (1e9, 0, 1)]:
        try:
            zero_memory_gb(*args)
        except ValueError:
            continue
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"zero_memory_gb{args} raised {type(e).__name__}, expected ValueError")
        raise AssertionError(f"zero_memory_gb{args} should raise ValueError")


def test_tp_by_hand():
    "tensor parallel by hand: x=[1,−1], W1=[[1,2],[3,−1]], W2=[[5],[7]], t=2 → partials [0] and [21], y = 21"
    x = _np.array([[1.0, -1.0]]); W1 = _np.array([[1.0, 2.0], [3.0, -1.0]]); W2 = _np.array([[5.0], [7.0]])
    got = tensor_parallel_mlp(x, W1, W2, 2)
    assert isinstance(got, tuple) and len(got) == 2, "tensor_parallel_mlp should return (y, partials)"
    y, parts = got
    assert len(parts) == 2, f"expected 2 partials, got {len(parts)}"
    _np.testing.assert_allclose(parts[0], [[0.0]], err_msg="rank 0 owns hidden unit 0: relu(1 − 3) · 5 = 0")
    _np.testing.assert_allclose(parts[1], [[21.0]], err_msg="rank 1 owns hidden unit 1: relu(2 + 1) · 7 = 21")
    _np.testing.assert_allclose(y, [[21.0]], err_msg="y = sum of partials (a row split of W1 would give 26)")


def test_tp_matches_dense():
    "tensor parallel = the unsplit MLP for t = 1, 2, 3, 4 with hidden size 10 (not divisible by 3 or 4), also for (B, T, d) input"
    W1 = _rng.normal(0, 1, (6, 10)); W2 = _rng.normal(0, 1, (10, 6))
    for x in (_rng.normal(0, 1, (5, 6)), _rng.normal(0, 1, (2, 3, 6))):
        want = _np.maximum(x @ W1, 0) @ W2
        for t in (1, 2, 3, 4):
            y, parts = tensor_parallel_mlp(x, W1, W2, t)
            assert len(parts) == t, f"t={t}: expected {t} partials, got {len(parts)}"
            assert _np.shape(y) == want.shape, f"t={t}: y has shape {_np.shape(y)}, expected {want.shape}"
            _np.testing.assert_allclose(y, want, rtol=1e-10, atol=1e-10, err_msg=f"t={t}, x shape {x.shape}")


def test_tp_partials():
    "each partial is relu(x @ W1[:, cols_i]) @ W2[cols_i, :] for the np.array_split column groups, not a row split of W1"
    x = _rng.normal(0, 1, (4, 6)); W1 = _rng.normal(0, 1, (6, 10)); W2 = _rng.normal(0, 1, (10, 6))
    for t in (2, 3, 4):
        _, parts = tensor_parallel_mlp(x, W1, W2, t)
        for i, c in enumerate(_np.array_split(_np.arange(10), t)):
            want = _np.maximum(x @ W1[:, c], 0) @ W2[c, :]
            _np.testing.assert_allclose(parts[i], want, rtol=1e-10, atol=1e-10, err_msg=f"t={t}, rank {i} (hidden units {list(c)})")
    rows = [_np.maximum(x[:, r] @ W1[r, :], 0) for r in _np.array_split(_np.arange(6), 2)]
    assert not _np.allclose(sum(rows) @ W2, _np.maximum(x @ W1, 0) @ W2), "reference check: a row split of W1 breaks relu"


def test_bubble_values():
    "pipeline bubble: p=4, m=4 → 3/7 of the time and 3/4 of the useful work; p=4, m=16 → 3/19 and 3/16; p=1 → 0"
    for (p, m), want in [((4, 4), (3 / 7, 3 / 4)), ((4, 16), (3 / 19, 3 / 16)), ((8, 32), (7 / 39, 7 / 32)), ((1, 5), (0.0, 0.0))]:
        got = pipeline_bubble(p, m)
        assert isinstance(got, tuple) and len(got) == 2, "pipeline_bubble should return (fraction_of_total, fraction_of_ideal)"
        _np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15, err_msg=f"p={p}, m={m}")


def test_bubble_interleaved():
    "interleaved schedule: v=2 halves the bubble relative to useful work (p=4, m=4 → 3/8, total share 3/11); v=4 quarters it"
    _np.testing.assert_allclose(pipeline_bubble(4, 4, v=2), (3 / 11, 3 / 8), rtol=1e-12)
    for p, m in [(4, 8), (8, 16), (6, 12)]:
        base = pipeline_bubble(p, m)[1]
        assert abs(pipeline_bubble(p, m, v=2)[1] - base / 2) < 1e-12, f"p={p}, m={m}: v=2 should halve {base}"
        assert abs(pipeline_bubble(p, m, v=4)[1] - base / 4) < 1e-12, f"p={p}, m={m}: v=4 should quarter {base}"


def test_bubble_invalid():
    "pipeline bubble: p < 1 or m < 1 raise ValueError"
    for args in [(0, 4), (4, 0), (-2, 8)]:
        try:
            pipeline_bubble(*args)
        except ValueError:
            continue
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"pipeline_bubble{args} raised {type(e).__name__}, expected ValueError")
        raise AssertionError(f"pipeline_bubble{args} should raise ValueError")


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
