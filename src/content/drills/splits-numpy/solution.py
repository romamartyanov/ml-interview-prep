import hashlib

import numpy as np


def group_kfold(groups, k):
    g = np.asarray(groups)
    uniq, inv, sizes = np.unique(g, return_inverse=True, return_counts=True)
    if k < 1 or k > len(uniq):
        raise ValueError(f"k={k} must be between 1 and the number of groups ({len(uniq)})")
    order = np.argsort(-sizes, kind="stable")          # biggest first; equal sizes keep np.unique order
    load = np.zeros(k, dtype=np.int64)
    group_fold = np.empty(len(uniq), dtype=np.int64)
    for gi in order:
        f = int(np.argmin(load))                        # smallest fold; ties -> lowest index
        group_fold[gi] = f
        load[f] += sizes[gi]
    return group_fold[inv.ravel()]


def time_series_splits(n, n_splits, test_size, gap=0):
    if n_splits < 1 or test_size < 1 or gap < 0:
        raise ValueError("need n_splits >= 1, test_size >= 1, gap >= 0")
    first_test = n - n_splits * test_size
    if first_test - gap <= 0:
        raise ValueError(f"not enough rows: n={n}, n_splits={n_splits}, test_size={test_size}, gap={gap}")
    idx = np.arange(n)
    splits = []
    for start in range(first_test, n, test_size):
        splits.append((idx[: start - gap], idx[start : start + test_size]))
    return splits


def stable_split(ids, test_percent, salt=""):
    def bucket(i):
        return int(hashlib.sha256((salt + str(i)).encode()).hexdigest(), 16) % 100

    return np.array([bucket(i) < test_percent for i in ids], dtype=bool)


def _unit_rows(a):
    a = np.asarray(a, dtype=float)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norms > 0, norms, 1.0)          # zero rows stay zero: similarity 0 with everything


def near_duplicates(train_emb, test_emb, threshold):
    tr, te = _unit_rows(train_emb), _unit_rows(test_emb)
    if len(te) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(tr) == 0:
        return np.full(len(te), -1, dtype=np.int64)
    sim = te @ tr.T                                     # (n_test, n_train) cosine similarities
    best = np.argmax(sim, axis=1)                       # ties -> lowest train index
    best_sim = sim[np.arange(len(te)), best]
    return np.where(best_sim >= threshold, best, -1).astype(np.int64)


def dedup_rate(train_emb, test_emb, threshold):
    match = near_duplicates(train_emb, test_emb, threshold)
    return float(np.mean(match >= 0)) if len(match) else 0.0


def nearest_centroid_fit_predict(X_train, y_train, X_test):
    classes = np.unique(y_train)
    centroids = np.stack([X_train[y_train == c].mean(axis=0) for c in classes])
    d2 = ((X_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return classes[np.argmin(d2, axis=1)]


def _abs_corr(X, y):
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    num = Xc.T @ yc
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    return np.abs(np.divide(num, den, out=np.zeros_like(num), where=den > 0))


def cv_score_with_selection(X, y, k_features, folds, select_inside=True):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = np.asarray(folds)
    accs = []
    for f in np.unique(folds):
        test = folds == f
        train = ~test
        rows = train if select_inside else np.ones(len(y), dtype=bool)
        score = _abs_corr(X[rows], y[rows].astype(float))
        cols = np.argsort(-score, kind="stable")[:k_features]
        pred = nearest_centroid_fit_predict(X[train][:, cols], y[train], X[test][:, cols])
        accs.append(np.mean(pred == y[test]))
    return float(np.mean(accs))
