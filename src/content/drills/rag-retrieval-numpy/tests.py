# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np


def _close(a, b, tol=1e-9):
    return _np.allclose(_np.asarray(a, dtype=float), _np.asarray(b, dtype=float), atol=tol, rtol=tol)


def _spans(x):
    return [tuple(int(v) for v in s) for s in x]


def test_chunk_hand():
    "chunk_tokens: 2,000 tokens, size 500, overlap 100"
    got = _spans(chunk_tokens(list(range(2000)), 500, 100))
    assert got == [(0, 500), (400, 900), (800, 1300), (1200, 1700), (1600, 2000)], got


def test_chunk_edges():
    "chunk_tokens: short input, empty input, exact fit, no tiny tail"
    assert _spans(chunk_tokens(list("abc"), 5, 2)) == [(0, 3)], "fewer tokens than size: one short chunk"
    assert _spans(chunk_tokens(list("abcde"), 5, 2)) == [(0, 5)], "exactly size tokens: one chunk"
    assert _spans(chunk_tokens([], 5, 2)) == [], "empty input: no chunks"
    assert _spans(chunk_tokens(list(range(10)), 5, 0)) == [(0, 5), (5, 10)], "no overlap, exact fit"
    assert _spans(chunk_tokens(list(range(11)), 5, 2)) == [(0, 5), (3, 8), (6, 11)], "stop after the chunk that reaches the end"
    assert _spans(chunk_tokens(list(range(6)), 5, 4)) == [(0, 5), (1, 6)], "overlap = size - 1"
    assert _spans(chunk_tokens(_np.arange(7), 3, 1)) == [(0, 3), (2, 5), (4, 7)], "numpy input"


def test_chunk_errors():
    "chunk_tokens: overlap >= size, negative overlap or size < 1 raise ValueError"
    for size, ov in [(5, 5), (5, 6), (5, -1), (0, 0)]:
        try:
            chunk_tokens(list(range(10)), size, ov)
        except ValueError:
            continue
        raise AssertionError(f"size={size}, overlap={ov} should raise ValueError")


def test_chunk_properties():
    "chunk_tokens: full coverage, shared overlap, chunk count formula"
    for n in [1, 7, 64, 65, 100, 513]:
        for size, ov in [(1, 0), (8, 0), (8, 3), (64, 16), (50, 49)]:
            s = _spans(chunk_tokens(list(range(n)), size, ov))
            want = 1 if n <= size else 1 + _math.ceil((n - size) / (size - ov))
            assert len(s) == want, f"n={n}, size={size}, overlap={ov}: {len(s)} chunks, expected {want}"
            assert s[0][0] == 0 and s[-1][1] == n, "chunks must start at 0 and end at n"
            for (a0, b0), (a1, b1) in zip(s, s[1:]):
                assert a1 == a0 + size - ov and b0 - a1 == ov, f"neighbours must share {ov} tokens"
            assert all(b - a <= size for a, b in s), "a chunk is longer than size"


def test_bm25_hand():
    "bm25_scores: hand example with two documents"
    docs = [["x", "y"], ["x", "x", "z", "w"]]
    # avgdl = 3. IDF(x) = ln(1 + 0.5 / 2.5) = ln 1.2, IDF(z) = ln(1 + 1.5 / 1.5) = ln 2
    assert _close(bm25_scores(["x"], docs), [_math.log(1.2) * 2.2 / 1.9, _math.log(1.2) * 4.4 / 3.5])
    assert _close(bm25_scores(["x"], docs), [0.211109171, 0.229204243], 1e-8)
    assert _close(bm25_scores(["z"], docs), [0.0, 0.609969519], 1e-8)
    assert _close(bm25_scores(["x", "z"], docs), bm25_scores(["x"], docs) + bm25_scores(["z"], docs))
    assert _close(bm25_scores(["x", "x"], docs), 2 * bm25_scores(["x"], docs)), "a repeated query term counts twice"


def test_bm25_idf():
    "bm25_scores: Lucene IDF; a term in every document is small but positive"
    N = 1000
    # every document has length 1, so |D| = avgdl and the term-frequency part is exactly 1: the score is the IDF
    def score_of(n):
        docs = [["t"] if i < n else ["u"] for i in range(N)]
        return float(_np.asarray(bm25_scores(["t"], docs))[0])
    assert _close(score_of(2), 5.992464047, 1e-8), "IDF for a term in 2 of 1,000 documents"
    assert _close(score_of(300), 1.203307025, 1e-8), "IDF for a term in 300 of 1,000 documents"
    s = score_of(1000)
    assert 0 < s < 0.001 and _close(s, _math.log(1 + 0.5 / 1000.5)), "a term in every document: small positive IDF"


def test_bm25_length_and_saturation():
    "bm25_scores: b = 0 ignores length; k1 caps term frequency; k1 = 0 ignores it"
    short, long, other = ["t", "a"], ["t"] + ["a"] * 30, ["c"]
    s0 = _np.asarray(bm25_scores(["t"], [short, long, other], 1.2, 0.0))
    assert _close(s0[0], s0[1]), "with b = 0 one match scores the same in a short and a long document"
    s1 = _np.asarray(bm25_scores(["t"], [short, long, other], 1.2, 0.75))
    assert s1[0] > s1[1], "with b > 0 the short document must score higher"
    docs = [["t"] * f + ["u"] * (20 - f) for f in (1, 3, 10)] + [["v"] * 20]
    s = _np.asarray(bm25_scores(["t"], docs)) / _math.log(1 + 1.5 / 3.5)   # all four documents have length 20
    assert _close(s[:3], [1.0, 6.6 / 4.2, 22 / 11.2]), "term-frequency part 1.0, 1.571, 1.964"
    assert all(v < 2.2 for v in s), "the term-frequency part can never reach k1 + 1"
    s_k0 = _np.asarray(bm25_scores(["t"], docs, 0.0))
    assert _close(s_k0[0], s_k0[2]), "with k1 = 0 the number of mentions does not matter"
    assert _np.isfinite(s_k0).all() and s_k0[3] == 0, "with k1 = 0 a document without the term must score 0, not NaN"


def test_bm25_empty():
    "bm25_scores: unknown terms and empty documents give zeros"
    docs = [["a", "b"], ["c"]]
    assert _close(bm25_scores(["zzz"], docs), [0.0, 0.0])
    assert _close(bm25_scores([], docs), [0.0, 0.0])
    assert _close(bm25_scores(["a"], [[], []]), [0.0, 0.0])
    assert len(_np.asarray(bm25_scores(["a"], docs))) == 2


def test_rrf_hand():
    "rrf: the worked example (A: 1st and 3rd beats C: 2nd and 2nd)"
    A, B, C, D = 0, 1, 2, 3
    got = [int(v) for v in rrf([[A, C, D], [B, C, A]])]
    # A = 1/61 + 1/63 = 0.032266, C = 2/62 = 0.032258, B = 1/61 = 0.016393, D = 1/63
    assert got == [A, C, B, D], got
    assert [int(v) for v in rrf([[5, 2, 9]], k=1)] == [5, 2, 9]


def test_rrf_order_and_ties():
    "rrf: identical rankings keep their order; ties go to the smaller id"
    assert [int(v) for v in rrf([[5, 2, 9, 1], [5, 2, 9, 1]])] == [5, 2, 9, 1], "identical rankings must keep the order"
    assert [int(v) for v in rrf([[7, 3], [3, 7]])] == [3, 7], "equal fused scores: smaller id first"
    got = [int(v) for v in rrf([[4], [8, 4, 6]])]
    assert got == [4, 8, 6], got


def test_recall():
    "recall_at_k: hand cases"
    assert _close(recall_at_k([4, 1, 9, 2], [1, 2], 2), 0.5)
    assert _close(recall_at_k([4, 1, 9, 2], [1, 2], 4), 1.0)
    assert _close(recall_at_k([4, 1], [1, 2, 3], 10), 1 / 3), "k larger than the list"
    assert _close(recall_at_k([4, 1], [], 2), 0.0), "nothing relevant: 0"
    assert _close(recall_at_k([], [1], 3), 0.0)


def test_mrr():
    "mrr: (1 + 1/3 + 0) / 3 = 0.444, and 0 when nothing relevant is retrieved"
    assert _close(mrr([[1, 2], [5, 6, 7], [8]], [[1], [7], [0]]), (1 + 1 / 3) / 3)
    assert _close(mrr([[1, 2, 3]], [[9]]), 0.0), "no relevant id in the list: 0"
    assert _close(mrr([[3, 1, 2]], [[2, 1]]), 0.5), "the first relevant id counts"
    assert _close(mrr([], []), 0.0)


def test_ndcg():
    "ndcg_at_k: binary example 0.693, ideal order 1, graded example, no relevant items 0"
    g = {2: 1, 3: 1}
    assert _close(ndcg_at_k([1, 2, 3, 4, 5], g, 5), 1.131 / 1.631, 1e-3)
    assert _close(ndcg_at_k([1, 2, 3, 4, 5], g, 5), 0.6934264036)
    assert _close(ndcg_at_k([3, 2, 1], g, 3), 1.0), "ideal order must score 1"
    graded = {10: 2, 11: 3, 12: 0, 13: 1}
    assert _close(ndcg_at_k([10, 11, 12, 13], graded, 4), 0.9079364505), "gain = the grade itself"
    assert _close(ndcg_at_k([11, 10, 13, 12], graded, 4), 1.0)
    assert _close(ndcg_at_k([1, 2], {}, 2), 0.0), "no relevant items: 0"
    assert _close(ndcg_at_k([1, 2, 3], {3: 1}, 2), 0.0), "the relevant item is below rank k"
    # IDCG uses the k best grades, even if the retrieved list does not contain them
    assert _close(ndcg_at_k([10], graded, 1), 2 / 3)


def test_no_mutation():
    "no function changes its inputs"
    toks = list(range(20))
    docs = [["a", "b"], ["b", "c", "c"]]
    q = ["b", "c"]
    rk = [[1, 2, 3], [3, 2, 1]]
    g = {1: 1, 2: 0}
    t0, d0, q0, r0, g0 = list(toks), [list(d) for d in docs], list(q), [list(r) for r in rk], dict(g)
    chunk_tokens(toks, 5, 2)
    bm25_scores(q, docs)
    rrf(rk)
    recall_at_k(rk[0], [1], 2)
    mrr(rk, [[1], [2]])
    ndcg_at_k(rk[0], g, 2)
    assert toks == t0 and docs == d0 and q == q0 and rk == r0 and g == g0, "an input was modified"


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
