import numpy as np


def best_split(x, y):
    # one feature, squared error. Candidates: midpoints between consecutive distinct sorted values of x.
    # left = x <= threshold. gain = SSE(parent) - SSE(left) - SSE(right), where SSE = sum((v - mean(v))**2).
    # Ties (gains within 1e-12): the smallest threshold wins. No candidate (fewer than 2 distinct x): (None, 0.0).
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n = len(xs)
    if n < 2:
        return None, 0.0
    cs, cs2 = np.cumsum(ys), np.cumsum(ys ** 2)
    total, total2 = cs[-1], cs2[-1]
    nl = np.arange(1, n)                       # left sizes for a cut after position i
    sl, sl2 = cs[:-1], cs2[:-1]
    sr, sr2 = total - sl, total2 - sl2
    nr = n - nl
    sse_parent = total2 - total ** 2 / n
    gain = sse_parent - (sl2 - sl ** 2 / nl) - (sr2 - sr ** 2 / nr)
    valid = xs[1:] > xs[:-1]                   # only cut between different values
    if not valid.any():
        return None, 0.0
    gain = np.where(valid, gain, -np.inf)
    best = gain.max()
    i = int(np.flatnonzero(gain >= best - 1e-12)[0])   # smallest threshold among ties
    return float((xs[i] + xs[i + 1]) / 2), float(gain[i])


def fit_stump(X, y):
    # best (feature, threshold) over all columns; ties: the smallest feature index wins.
    # leaf values are the means of y on each side. No split possible: feature 0, threshold inf, both leaves = mean(y).
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    best_j, best_t, best_g = None, None, -np.inf
    for j in range(X.shape[1]):
        t, g = best_split(X[:, j], y)
        if t is not None and g > best_g + 1e-12:
            best_j, best_t, best_g = j, t, g
    if best_j is None:
        m = float(y.mean())
        return {"feature": 0, "threshold": np.inf, "left": m, "right": m}
    left = X[:, best_j] <= best_t
    return {"feature": best_j, "threshold": best_t, "left": float(y[left].mean()), "right": float(y[~left].mean())}


def predict_stump(stump, X):
    X = np.asarray(X, dtype=float)
    return np.where(X[:, stump["feature"]] <= stump["threshold"], stump["left"], stump["right"])


def gradient_boost(X, y, n_trees, lr):
    # squared error: F0 = mean(y); each round fit a stump to the residuals y - F and add lr * stump.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    f0 = float(y.mean())
    F = np.full(len(y), f0)
    stumps = []
    for _ in range(n_trees):
        s = fit_stump(X, y - F)
        stumps.append(s)
        F = F + lr * predict_stump(s, X)

    def predict(Xnew):
        Xnew = np.asarray(Xnew, dtype=float)
        out = np.full(Xnew.shape[0], f0)
        for s in stumps:
            out = out + lr * predict_stump(s, Xnew)
        return out

    return predict
