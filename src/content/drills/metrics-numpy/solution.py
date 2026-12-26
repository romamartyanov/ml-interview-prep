import numpy as np


def confusion(y_true, y_score, threshold):
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_score, dtype=float) >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    return tp, fp, fn, tn


def precision_recall_f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    return float(p), float(r), float(f1)


def _average_ranks(x):
    # 1-based ranks; equal values share the mean of their ranks
    order = np.argsort(x, kind="mergesort")
    _, start, counts = np.unique(x[order], return_index=True, return_counts=True)
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(start + (counts + 1) / 2, counts)
    return ranks


def roc_auc(y_true, y_score):
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, y_score):
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tps, fps = np.cumsum(y_sorted), np.cumsum(~y_sorted)
    last = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s) - 1]   # last item of each group of equal scores
    tp, fp = tps[last], fps[last]
    precision, recall = tp / (tp + fp), tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def ece(y_true, prob, n_bins=10):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    if len(p) == 0:
        return 0.0
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)                # p = 1 goes into the last bin
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def ndcg_at_k(relevance, k):
    r = np.asarray(relevance, dtype=float)
    k = min(k, len(r))
    if k <= 0:
        return 0.0
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = np.sum((2 ** r[:k] - 1) * disc)
    idcg = np.sum((2 ** np.sort(r)[::-1][:k] - 1) * disc)
    return float(dcg / idcg) if idcg > 0 else 0.0


def mrr(rankings):
    if len(rankings) == 0:
        return 0.0
    rr = []
    for r in rankings:
        hits = np.flatnonzero(np.asarray(r) > 0)
        rr.append(1 / (hits[0] + 1) if len(hits) else 0.0)
    return float(np.mean(rr))
