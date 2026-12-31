# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np


def _close(a, b, tol=1e-9):
    return _np.allclose(_np.asarray(a, dtype=float), _np.asarray(b, dtype=float), atol=tol, rtol=tol)


def _ref_topk(X, q, k, metric):
    # reference: a plain Python loop with an explicit (score, index) sort
    X = _np.asarray(X, dtype=float)
    q = _np.asarray(q, dtype=float)
    rows = []
    for i, x in enumerate(X):
        if metric == "l2":
            s = float(((x - q) ** 2).sum())
        elif metric == "ip":
            s = -float(x @ q)
        else:
            s = -float(x @ q) / float(_np.linalg.norm(x) * _np.linalg.norm(q))
        rows.append((s, i))
    rows.sort()
    return [i for _, i in rows[:k]]


def _clustered(n=600, d=16, c=8, seed=0):
    rng = _np.random.default_rng(seed)
    centres = rng.normal(size=(c, d)) * 3
    X = centres[rng.integers(0, c, n)] + rng.normal(size=(n, d))
    Q = centres[rng.integers(0, c, 20)] + rng.normal(size=(20, d))
    return X, Q


def _ivf_setup():
    X, Q = _clustered()
    rng = _np.random.default_rng(1)
    C = X[rng.choice(len(X), 12, replace=False)].copy()   # centroids picked from the data (no k-means needed)
    return X, Q, C


def _pq_setup(m=4, ksub=16, d=16, seed=2):
    rng = _np.random.default_rng(seed)
    X = rng.normal(size=(300, d))
    B = rng.normal(size=(m, ksub, d // m))
    return X, B


def test_exact_l2_hand():
    "exact_topk l2: q = (0, 0), points (3, 4) (1, 0) (0, 2) (−1, −1) → order [1, 3, 2, 0]"
    X = [[3, 4], [1, 0], [0, 2], [-1, -1]]
    got = exact_topk(X, [0, 0], 4, "l2")
    assert list(_np.asarray(got)) == [1, 3, 2, 0], f"got {list(_np.asarray(got))}, expected [1, 3, 2, 0] (squared distances 25, 1, 4, 2)"
    got = exact_topk(X, [0, 0], 2, "l2")
    assert list(_np.asarray(got)) == [1, 3], f"k = 2: got {list(_np.asarray(got))}, expected [1, 3]"


def test_exact_ip_vs_l2():
    "exact_topk: inner product prefers long vectors (MIPS); cosine ignores length"
    X = [[0.9, 0.0], [3.0, 3.0]]
    l2 = list(_np.asarray(exact_topk(X, [1, 0], 1, "l2")))
    ip = list(_np.asarray(exact_topk(X, [1, 0], 1, "ip")))
    cs = list(_np.asarray(exact_topk(X, [1, 0], 1, "cos")))
    assert l2 == [0], f"l2: got {l2}, expected [0] ((0.9, 0) is closest)"
    assert ip == [1], f"ip: got {ip}, expected [1] (3·1 + 3·0 = 3 > 0.9): larger inner product must come first"
    assert cs == [0], f"cos: got {cs}, expected [0] (cos = 1 vs 0.707)"


def test_exact_ties():
    "exact_topk: equal distances go to the lower index"
    X = [[1, 0], [0, 1], [-1, 0], [0, -1], [2, 0]]
    got = list(_np.asarray(exact_topk(X, [0, 0], 3, "l2")))
    assert got == [0, 1, 2], f"l2 ties: got {got}, expected [0, 1, 2]"
    got = list(_np.asarray(exact_topk([[1, 1], [2, 0], [0, 2]], [1, 1], 3, "ip")))
    assert got == [0, 1, 2], f"ip ties (all inner products are 2): got {got}, expected [0, 1, 2]"


def test_exact_random_reference():
    "exact_topk matches a brute-force reference on random data for l2, ip and cos"
    rng = _np.random.default_rng(3)
    X = rng.normal(size=(400, 12))
    for t in range(5):
        q = rng.normal(size=12)
        for metric in ("l2", "ip", "cos"):
            got = list(_np.asarray(exact_topk(X, q, 10, metric)))
            want = _ref_topk(X, q, 10, metric)
            assert got == want, f"{metric}, query {t}: got {got}, expected {want}"


def test_cos_equals_ip_normalised():
    "on L2-normalised data cos, ip and l2 give the same ranking; cos does not change when rows are rescaled"
    rng = _np.random.default_rng(4)
    X = rng.normal(size=(300, 8))
    Xn = X / _np.linalg.norm(X, axis=1, keepdims=True)
    q = rng.normal(size=8)
    qn = q / _np.linalg.norm(q)
    a = list(_np.asarray(exact_topk(Xn, qn, 15, "cos")))
    b = list(_np.asarray(exact_topk(Xn, qn, 15, "ip")))
    c = list(_np.asarray(exact_topk(Xn, qn, 15, "l2")))
    assert a == b == c, f"normalised data: cos {a}, ip {b}, l2 {c} should be equal (||a - b||² = 2 − 2 cos)"
    scaled = X * rng.uniform(0.1, 10, size=(300, 1))
    d = list(_np.asarray(exact_topk(scaled, q, 15, "cos")))
    e = list(_np.asarray(exact_topk(X, q, 15, "cos")))
    assert d == e, "cos must not depend on the length of the rows: divide by both norms"


def test_exact_shapes():
    "exact_topk returns k integer indices and does not modify its inputs; lists work too"
    rng = _np.random.default_rng(5)
    X = rng.normal(size=(50, 4))
    X0 = X.copy()
    q = rng.normal(size=4)
    q0 = q.copy()
    got = _np.asarray(exact_topk(X, q, 7, "cos"))
    assert got.shape == (7,), f"shape {got.shape}, expected (7,)"
    assert _np.issubdtype(got.dtype, _np.integer), f"dtype {got.dtype}, expected an integer type"
    assert (X == X0).all() and (q == q0).all(), "exact_topk modified X or q (normalise a copy)"
    got = _np.asarray(exact_topk(X.tolist(), q.tolist(), 3, "l2"))
    assert got.shape == (3,), "Python lists as input must work (use np.asarray)"


def test_recall_cases():
    "recall_at_k: |approx ∩ exact| / k; order does not matter; extra entries beyond k do not count; fewer entries are misses"
    cases = [
        (([1, 2, 3], [1, 2, 3]), 1.0),
        (([3, 2, 1], [1, 2, 3]), 1.0),
        (([1, 9, 8, 2], [1, 2, 3, 4]), 0.5),
        (([7, 8], [1, 2]), 0.0),
        (([1], [1, 2, 3, 4]), 0.25),
        (([5, 1, 2, 3], [1, 2, 3]), 2 / 3),
        ((_np.array([4, 0]), _np.array([0, 4])), 1.0),
    ]
    for (a, e), want in cases:
        got = recall_at_k(a, e)
        assert _close(got, want), f"recall_at_k({list(a)}, {list(e)}) = {got}, expected {want:.4f}"


def test_ivf_build_lists():
    "ivf_build: every vector is in exactly one list, the list of its nearest centroid, in ascending order"
    X, _, C = _ivf_setup()
    lists = ivf_build(X, C)
    assert len(lists) == len(C), f"{len(lists)} lists for {len(C)} centroids"
    allids = _np.sort(_np.concatenate([_np.asarray(l, dtype=int) for l in lists]))
    assert (allids == _np.arange(len(X))).all(), "each vector must appear in exactly one list"
    for c, l in enumerate(lists):
        l = _np.asarray(l, dtype=int)
        assert (_np.diff(l) > 0).all(), f"list {c} is not in ascending order"
        for i in l:
            dist = ((C - X[i]) ** 2).sum(1)
            assert int(_np.argmin(dist)) == c, f"vector {i} is in list {c}, but its nearest centroid is {int(_np.argmin(dist))}"


def test_ivf_build_ties():
    "ivf_build: a vector equally close to two centroids goes to the lower centroid"
    lists = ivf_build([[0.0, 0.0], [5.0, 0.0], [-3.0, 0.0]], [[-1.0, 0.0], [1.0, 0.0]])
    got = [list(_np.asarray(l, dtype=int)) for l in lists]
    assert got == [[0, 2], [1]], f"got {got}, expected [[0, 2], [1]] ((0, 0) is at distance 1 from both centroids)"


def test_ivf_full_probe_is_exact():
    "ivf_search with nprobe = nlist returns exactly exact_topk(l2)"
    X, Q, C = _ivf_setup()
    lists = ivf_build(X, C)
    for t, q in enumerate(Q):
        got = list(_np.asarray(ivf_search(X, C, lists, q, 10, len(C))))
        want = _ref_topk(X, q, 10, "l2")
        assert got == want, f"query {t}: got {got}, expected {want}"


def test_ivf_border_hand():
    "ivf_search: with nprobe = 1 a true neighbour just across the cell border is missed; nprobe = 2 finds it"
    X = [[0.9, 0.0], [1.2, 0.0], [-1.0, 0.0], [3.0, 0.0]]
    C = [[-1.0, 0.0], [2.0, 0.0]]                       # the border is at x = 0.5
    lists = ivf_build(X, C)
    q = [0.4, 0.0]                                      # in cell 0; its nearest point (0.9, 0) is in cell 1
    got1 = list(_np.asarray(ivf_search(X, C, lists, q, 1, 1)))
    got2 = list(_np.asarray(ivf_search(X, C, lists, q, 1, 2)))
    assert got1 == [2], f"nprobe = 1: got {got1}, expected [2] (only cell 0 is scanned)"
    assert got2 == [0], f"nprobe = 2: got {got2}, expected [0]"
    got = list(_np.asarray(ivf_search(X, C, lists, q, 3, 1)))
    assert got == [2], f"k = 3 but cell 0 holds one vector: got {got}, expected [2] (return what you have)"


def test_ivf_recall_rises():
    "ivf_search: mean recall@10 rises with nprobe and reaches 1 at nprobe = nlist"
    X, Q, C = _ivf_setup()
    lists = ivf_build(X, C)
    def rec(p):
        return _np.mean([recall_at_k(ivf_search(X, C, lists, q, 10, p), _ref_topk(X, q, 10, "l2")) for q in Q])
    r = [rec(p) for p in (1, 3, 12)]
    assert r[0] < r[2] and r[0] <= r[1] <= r[2], f"recall at nprobe 1, 3, 12 = {[round(v, 3) for v in r]} should rise"
    assert _close(r[2], 1.0), f"nprobe = nlist: recall {r[2]}, expected 1.0"


def test_pq_encode_hand():
    "pq_encode: m = 2, two centroids per sub-space; (9, 1 | 4, 4) → codes [1, 1]"
    B = _np.array([[[0.0, 0.0], [10.0, 0.0]], [[0.0, 1.0], [5.0, 5.0]]])
    got = _np.asarray(pq_encode([[9, 1, 4, 4], [0, 0, 0, 2]], B))
    assert got.shape == (2, 2), f"shape {got.shape}, expected (2, 2) = (n, m)"
    assert got.tolist() == [[1, 1], [0, 0]], f"got {got.tolist()}, expected [[1, 1], [0, 0]]"


def test_pq_encode_shapes():
    "pq_encode: (n, m) uint8 codes below ksub; each code is the nearest sub-centroid"
    X, B = _pq_setup()
    codes = _np.asarray(pq_encode(X, B))
    assert codes.shape == (300, 4), f"shape {codes.shape}, expected (300, 4)"
    assert codes.dtype == _np.uint8, f"dtype {codes.dtype}, expected uint8 (one byte per sub-vector)"
    assert codes.max() < 16, "a code must be below ksub"
    j, i = 2, 17
    sub = X[i, j * 4:(j + 1) * 4]
    want = int(_np.argmin(((B[j] - sub) ** 2).sum(1)))
    assert int(codes[i, j]) == want, f"codes[{i}, {j}] = {int(codes[i, j])}, expected {want}"


def test_pq_adc_hand():
    "pq_adc: q = 0, codes [1, 1] → ||(10, 0)||² + ||(5, 5)||² = 150"
    B = _np.array([[[0.0, 0.0], [10.0, 0.0]], [[0.0, 1.0], [5.0, 5.0]]])
    got = _np.asarray(pq_adc([0, 0, 0, 0], [[1, 1], [0, 0]], B), dtype=float)
    assert got.shape == (2,), f"shape {got.shape}, expected (2,)"
    assert _close(got, [150.0, 1.0]), f"got {got.tolist()}, expected [150, 1]"


def test_pq_adc_equals_decoded():
    "pq_adc equals the exact squared distance from the query to the decoded vector (and only approximates the true one)"
    X, B = _pq_setup()
    codes = _np.asarray(pq_encode(X, B))
    rng = _np.random.default_rng(6)
    q = rng.normal(size=16)
    got = _np.asarray(pq_adc(q, codes, B), dtype=float)
    decoded = _np.concatenate([B[j][codes[:, j].astype(int)] for j in range(4)], axis=1)
    want = ((decoded - q) ** 2).sum(1)
    assert got.shape == (300,), f"shape {got.shape}, expected (300,)"
    assert _close(got, want, 1e-9), f"max error {float(_np.abs(got - want).max()):.3g}: ADC must equal ||q − decode(code)||²"
    true = ((X - q) ** 2).sum(1)
    assert not _close(got, true, 1e-6), "ADC distances should not equal the true distances (the codes are lossy)"


def test_no_mutation():
    "no function changes its inputs"
    X, Q, C = _ivf_setup()
    X0, C0 = X.copy(), C.copy()
    lists = ivf_build(X, C)
    ivf_search(X, C, lists, Q[0], 5, 3)
    exact_topk(X, Q[0], 5, "cos")
    Xp, B = _pq_setup()
    Xp0, B0 = Xp.copy(), B.copy()
    codes = _np.asarray(pq_encode(Xp, B))
    c0 = codes.copy()
    pq_adc(Xp[0], codes, B)
    assert (X == X0).all() and (C == C0).all(), "X or the centroids were modified"
    assert (Xp == Xp0).all() and (B == B0).all() and (codes == c0).all(), "PQ inputs were modified"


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
