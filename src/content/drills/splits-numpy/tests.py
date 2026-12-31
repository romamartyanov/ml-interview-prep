# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import hashlib as _hashlib
import json as _json
import math as _math
import warnings as _warnings
import numpy as _np


def _sha_bucket(i, salt=""):
    return int(_hashlib.sha256((salt + str(i)).encode()).hexdigest(), 16) % 100


def _noise_data(seed, n=60, p=2000):
    rng = _np.random.default_rng(seed)
    y = _np.array([0, 1] * (n // 2))
    rng.shuffle(y)
    return rng.normal(size=(n, p)), y


def _ref_cv(X, y, k, folds, inside):
    # independent reference: Pearson |r| per column, top k, nearest centroid, mean of fold accuracies
    accs = []
    for f in sorted(set(folds.tolist())):
        te = folds == f
        tr = ~te
        rows = tr if inside else _np.ones(len(y), dtype=bool)
        Xs, ys = X[rows], y[rows].astype(float)
        r = _np.array([abs(_np.corrcoef(Xs[:, j], ys)[0, 1]) for j in range(X.shape[1])])
        cols = _np.argsort(-r, kind="stable")[:k]
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        c0, c1 = Xtr[y[tr] == 0].mean(0), Xtr[y[tr] == 1].mean(0)
        pred = (((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int)
        accs.append(_np.mean(pred == y[te]))
    return float(_np.mean(accs))


# ---------- group_kfold ----------

def test_group_kfold_example():
    "group_kfold: hand examples (biggest group first, into the smallest fold; ties go to the lowest fold)"
    got = group_kfold([0, 0, 0, 1, 1, 2, 3, 3, 3, 3], 2)
    want = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert _np.asarray(got).tolist() == want, f"got {_np.asarray(got).tolist()}, expected {want} (sizes 4, 3, 2, 1 → folds 0, 1, 1, 0)"
    got = group_kfold(["d", "b", "a", "c", "b", "d", "a", "c"], 3)
    want = [0, 1, 0, 2, 1, 0, 0, 2]
    assert _np.asarray(got).tolist() == want, f"equal sizes: got {_np.asarray(got).tolist()}, expected {want} (sorted order a, b, c, d → folds 0, 1, 2, 0; a tie goes to the lowest fold)"
    assert _np.issubdtype(_np.asarray(got).dtype, _np.integer), "return an integer array"


def test_group_kfold_groups_intact():
    "group_kfold: no group is split across folds, every row gets a fold in 0..k−1, all k folds are used"
    rng = _np.random.default_rng(1)
    for n_groups, k in ((30, 5), (12, 3), (7, 7)):
        sizes = rng.integers(1, 15, n_groups)
        groups = _np.repeat(_np.array([f"user{i}" for i in range(n_groups)]), sizes)
        groups = groups[rng.permutation(len(groups))]
        fold = _np.asarray(group_kfold(groups, k))
        assert fold.shape == (len(groups),), f"shape {fold.shape}, expected ({len(groups)},)"
        assert fold.min() >= 0 and fold.max() <= k - 1, f"fold ids must be in 0..{k - 1}"
        for g in set(groups.tolist()):
            fs = set(fold[groups == g].tolist())
            assert len(fs) == 1, f"group {g} is split across folds {sorted(fs)}"
        assert len(set(fold.tolist())) == k, f"only {len(set(fold.tolist()))} of {k} folds are used"


def test_group_kfold_balance():
    "group_kfold: fold sizes differ by at most the largest group; deterministic; ValueError if k > number of groups"
    rng = _np.random.default_rng(2)
    for trial in range(5):
        groups = _np.floor(rng.exponential(6, 500)).astype(int)   # uneven sizes: group 0 is big, the tail is tiny
        k = 5
        fold = _np.asarray(group_kfold(groups, k))
        counts = _np.bincount(fold, minlength=k)
        biggest = _np.unique(groups, return_counts=True)[1].max()
        assert counts.max() - counts.min() <= biggest, f"fold sizes {counts.tolist()} differ by more than the largest group ({biggest})"
        again = _np.asarray(group_kfold(list(groups), k))
        assert (again == fold).all(), "same groups (list instead of array) gave a different assignment: must be deterministic"
    try:
        group_kfold([1, 1, 2, 2, 3], 4)
    except ValueError:
        pass
    else:
        raise AssertionError("3 groups, k = 4: expected ValueError")


# ---------- time_series_splits ----------

def test_ts_example():
    "time_series_splits: n = 10, 3 splits, test_size = 2, gap = 1 → train [0..2] test [4, 5]; [0..4] [6, 7]; [0..6] [8, 9]"
    got = time_series_splits(10, 3, 2, gap=1)
    want = [([0, 1, 2], [4, 5]), ([0, 1, 2, 3, 4], [6, 7]), ([0, 1, 2, 3, 4, 5, 6], [8, 9])]
    assert len(got) == 3, f"expected 3 splits, got {len(got)}"
    for i, ((tr, te), (wtr, wte)) in enumerate(zip(got, want)):
        assert _np.asarray(tr).tolist() == wtr and _np.asarray(te).tolist() == wte, f"split {i}: got train {_np.asarray(tr).tolist()}, test {_np.asarray(te).tolist()}; expected {wtr}, {wte}"
    got0 = time_series_splits(10, 3, 2)
    assert _np.asarray(got0[0][0]).tolist() == [0, 1, 2, 3], f"gap = 0: first train should be [0, 1, 2, 3], got {_np.asarray(got0[0][0]).tolist()}"


def test_ts_properties():
    "time_series_splits: train ends gap rows before the test block, test blocks are consecutive and end at n, train grows"
    for n, s, t, gap in ((100, 5, 10, 3), (50, 4, 7, 0), (23, 2, 5, 12), (1000, 10, 37, 24)):
        splits = time_series_splits(n, s, t, gap=gap)
        assert len(splits) == s, f"n={n}: expected {s} splits, got {len(splits)}"
        tests = _np.concatenate([_np.asarray(te) for _, te in splits])
        assert tests.tolist() == list(range(n - s * t, n)), f"n={n}: test blocks must be the last {s}×{t} rows, in order, without overlap"
        prev = 0
        for tr, te in splits:
            tr, te = _np.asarray(tr), _np.asarray(te)
            assert len(te) == t, f"test block has {len(te)} rows, expected {t}"
            assert len(tr) > prev, "each train set must be longer than the one before"
            prev = len(tr)
            assert tr.tolist() == list(range(te[0] - gap)), f"n={n}, gap={gap}: train must be rows 0..{te[0] - gap - 1} (everything before the test block minus the gap)"
            assert tr.max() < te.min() - gap, "the gap rows just before the test block must not be in train"


def test_ts_errors():
    "time_series_splits: ValueError when the first train set would be empty (n = 6, 3 × 2), works with one train row (n = 7)"
    assert len(time_series_splits(7, 3, 2)[0][0]) == 1, "n = 7, 3 splits of 2: the first train set has exactly 1 row"
    for args in ((6, 3, 2, 0), (7, 3, 2, 1), (5, 3, 2, 0), (10, 2, 3, 4)):
        try:
            time_series_splits(*args[:3], gap=args[3])
        except ValueError:
            continue
        raise AssertionError(f"n={args[0]}, n_splits={args[1]}, test_size={args[2]}, gap={args[3]}: expected ValueError (no rows left for the first train set)")


# ---------- stable_split ----------

def test_stable_rule():
    "stable_split: exactly int(sha256(salt + str(id)), 16) % 100 < test_percent, for int and str ids; returns a bool array"
    ids = [0, 1, 2, 42, 1234567, "alice", "bob", "user_17", "", "ünïcode"] + list(range(100, 400))
    for pct, salt in ((30, ""), (50, "v2:"), (10, "seed")):
        got = _np.asarray(stable_split(ids, pct, salt=salt))
        want = [_sha_bucket(i, salt) < pct for i in ids]
        assert got.dtype == bool, f"return a boolean mask, got dtype {got.dtype}"
        bad = [i for i, a, b in zip(ids, got.tolist(), want) if a != b]
        assert not bad, f"pct={pct}, salt={salt!r}: wrong side for ids {bad[:5]} (bucket < test_percent, strictly)"
    assert not _np.asarray(stable_split(ids, 0)).any(), "test_percent = 0 puts nothing in test"
    assert _np.asarray(stable_split(ids, 100)).all(), "test_percent = 100 puts everything in test"


def test_stable_stability():
    "stable_split: an id keeps its side when the list is shuffled or extended; duplicates of an id always agree"
    rng = _np.random.default_rng(3)
    ids = [f"img_{i}" for i in range(2000)]
    base = dict(zip(ids, _np.asarray(stable_split(ids, 20)).tolist()))
    shuffled = [ids[j] for j in rng.permutation(len(ids))]
    for i, m in zip(shuffled, _np.asarray(stable_split(shuffled, 20)).tolist()):
        assert base[i] == m, f"{i} changed side after shuffling the list"
    bigger = ids + [f"img_{i}" for i in range(2000, 5000)]
    for i, m in zip(bigger[:2000], _np.asarray(stable_split(bigger, 20)).tolist()[:2000]):
        assert base[i] == m, f"{i} changed side after new ids were added"
    dup = ["a", "b", "a", "c", "a", "b"] * 5
    mask = _np.asarray(stable_split(dup, 50))
    for v in set(dup):
        sides = set(mask[[d == v for d in dup]].tolist())
        assert len(sides) == 1, f"duplicates of {v!r} ended up on both sides"


def test_stable_share_salt():
    "stable_split: about test_percent of 10,000 ids land in test; a different salt gives a different assignment"
    ids = list(range(10000))
    for pct in (10, 20, 50):
        share = float(_np.mean(stable_split(ids, pct)))
        tol = 5 * _math.sqrt(pct / 100 * (1 - pct / 100) / len(ids))     # 5 binomial standard deviations
        assert abs(share - pct / 100) <= tol, f"pct={pct}: {share:.4f} of ids in test, expected {pct / 100} ± {tol:.4f}"
    a = _np.asarray(stable_split(ids, 20, salt=""))
    b = _np.asarray(stable_split(ids, 20, salt="2025-retrain"))
    agree = float(_np.mean(a == b))
    assert agree < 0.8, f"salts '' and '2025-retrain' agree on {agree:.3f} of ids; independent splits agree on about 0.68"


# ---------- near_duplicates / dedup_rate ----------

def test_neardup_exact():
    "near_duplicates: exact and rescaled copies are found with the right index; ties go to the lowest index; similarity = threshold counts"
    rng = _np.random.default_rng(4)
    train = rng.normal(size=(50, 16)) * rng.uniform(0.1, 10, (50, 1))
    src = _np.array([7, 0, 49, 23])
    test = _np.vstack([train[7], 3.0 * train[0], 0.01 * train[49], train[23]])
    got = _np.asarray(near_duplicates(train, test, 0.999))
    assert got.tolist() == src.tolist(), f"got {got.tolist()}, expected {src.tolist()} (cosine ignores length: normalise both sides)"
    assert _np.issubdtype(got.dtype, _np.integer), "return an integer array"
    train2 = _np.vstack([train[:5], train[3], train[5:]])              # row 3 duplicated at index 5
    got = _np.asarray(near_duplicates(train2, train[3:4], 0.999))
    assert got.tolist() == [3], f"two equal train rows (3 and 5): expected the lower index 3, got {got.tolist()}"
    got = _np.asarray(near_duplicates(_np.array([[1.0, 0.0], [0.0, 1.0]]), _np.array([[3.0, 4.0]]), 0.8))
    assert got.tolist() == [1], f"cosine([3, 4], [0, 1]) = 0.8 equals the threshold 0.8: expected [1] (>=), got {got.tolist()}"


def test_neardup_perturbed():
    "near_duplicates: slightly perturbed copies are found at 0.99, unrelated random vectors are not (any norm)"
    rng = _np.random.default_rng(5)
    train = rng.normal(size=(200, 64)) * 5
    src = rng.choice(200, 30, replace=False)
    noisy = train[src] + rng.normal(size=(30, 64)) * 0.05 * 5          # about 0.999 cosine to the source
    unrelated = rng.normal(size=(30, 64)) * 5
    got = _np.asarray(near_duplicates(train, _np.vstack([noisy, unrelated]), 0.99))
    assert got[:30].tolist() == src.tolist(), "some perturbed copies were not matched to their source row"
    assert (got[30:] == -1).all(), f"{int((got[30:] != -1).sum())} unrelated vectors were flagged as duplicates (did you normalise?)"
    r = dedup_rate(train, _np.vstack([noisy, unrelated]), 0.99)
    assert abs(r - 0.5) < 1e-12, f"dedup_rate: got {r}, expected 0.5 (30 of 60 test rows have a near-duplicate)"


def test_neardup_zero():
    "near_duplicates: zero vectors give −1 and never match; no NaN, no division warnings"
    train = _np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    test = _np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        got = _np.asarray(near_duplicates(train, test, 0.9))
        r = dedup_rate(train, test, 0.9)
    assert got.tolist() == [-1, 1, -1], f"got {got.tolist()}, expected [-1, 1, -1]"
    assert abs(r - 1 / 3) < 1e-12, f"dedup_rate: got {r}, expected 1/3"


def test_neardup_bruteforce():
    "near_duplicates and dedup_rate match a brute-force loop over all pairs"
    rng = _np.random.default_rng(6)
    for n_tr, n_te, d, thr in ((80, 40, 8, 0.9), (150, 60, 3, 0.98), (30, 30, 32, 0.5)):
        train = rng.normal(size=(n_tr, d))
        test = rng.normal(size=(n_te, d))
        test[: n_te // 3] = train[rng.choice(n_tr, n_te // 3)] + rng.normal(size=(n_te // 3, d)) * 0.1
        got = _np.asarray(near_duplicates(train, test, thr))
        want = []
        for q in test:
            sims = [float(q @ t) / (_math.sqrt(q @ q) * _math.sqrt(t @ t)) for t in train]
            j = max(range(n_tr), key=lambda i: (sims[i], -i))
            want.append(j if sims[j] >= thr else -1)
        assert got.tolist() == want, f"n_train={n_tr}, d={d}, threshold={thr}: {int((got != _np.array(want)).sum())} rows differ from the brute-force answer"
        r = dedup_rate(train, test, thr)
        assert abs(r - _np.mean(_np.array(want) >= 0)) < 1e-12, f"dedup_rate {r} does not match the share of matched test rows"


# ---------- cv_score_with_selection ----------

def test_cv_noise_leak():
    "cv_score_with_selection: on pure noise (60 rows, 2,000 features, k = 20) selecting on ALL rows scores far above chance (> 0.8)"
    folds = _np.arange(60) % 5
    scores = [cv_score_with_selection(*_noise_data(s), 20, folds, select_inside=False) for s in range(5)]
    m = float(_np.mean(scores))
    assert m > 0.8, f"mean accuracy {m:.3f} over 5 noise datasets with selection on all rows; the leak should push it above 0.8"


def test_cv_noise_honest():
    "cv_score_with_selection: on the same noise, selecting inside each fold stays near chance (0.3–0.65)"
    folds = _np.arange(60) % 5
    scores = [cv_score_with_selection(*_noise_data(s), 20, folds, select_inside=True) for s in range(5)]
    m = float(_np.mean(scores))
    assert 0.3 <= m <= 0.65, f"mean accuracy {m:.3f} over 5 noise datasets with selection on training rows only; expected chance level"


def test_cv_signal():
    "cv_score_with_selection: with 10 real features (shift 1.5) both versions score above 0.85"
    rng = _np.random.default_rng(7)
    y = _np.array([0, 1] * 30)
    rng.shuffle(y)
    X = rng.normal(size=(60, 2000))
    X[:, :10] += 1.5 * y[:, None]
    folds = _np.arange(60) % 5
    a = cv_score_with_selection(X, y, 20, folds, select_inside=True)
    b = cv_score_with_selection(X, y, 20, folds, select_inside=False)
    assert a > 0.85 and b > 0.85, f"real signal: inside = {a:.3f}, all rows = {b:.3f}; both should be above 0.85"


def test_cv_reference():
    "cv_score_with_selection matches a reference (|Pearson r| on the right rows, top k, nearest centroid, mean over folds)"
    rng = _np.random.default_rng(8)
    X = rng.normal(size=(45, 120))
    y = (X[:, 0] + X[:, 1] + rng.normal(size=45) * 2 > 0).astype(int)
    folds = rng.permutation(_np.arange(45) % 4)
    for inside in (True, False):
        for k in (1, 5, 30):
            got, want = cv_score_with_selection(X, y, k, folds, select_inside=inside), _ref_cv(X, y, k, folds, inside)
            assert abs(got - want) < 1e-12, f"select_inside={inside}, k={k}: got {got:.6f}, expected {want:.6f}"


def test_no_mutation():
    "no function changes its inputs"
    rng = _np.random.default_rng(9)
    groups = _np.array([3, 1, 2, 1, 3, 3])
    emb_tr, emb_te = rng.normal(size=(10, 4)) * 3, rng.normal(size=(5, 4)) * 3
    X, y = rng.normal(size=(20, 30)), _np.array([0, 1] * 10)
    folds = _np.arange(20) % 4
    ids = ["b", "a", "c"]
    keep = [a.copy() for a in (groups, emb_tr, emb_te, X, y, folds)]
    group_kfold(groups, 2); near_duplicates(emb_tr, emb_te, 0.5); dedup_rate(emb_tr, emb_te, 0.5)
    stable_split(ids, 50); cv_score_with_selection(X, y, 3, folds, select_inside=True)
    for a, b, name in zip((groups, emb_tr, emb_te, X, y, folds), keep, ("groups", "train_emb", "test_emb", "X", "y", "folds")):
        assert (a == b).all(), f"{name} was modified (normalise or sort a copy, not in place)"
    assert ids == ["b", "a", "c"], "ids was modified"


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
