import numpy as np


def best_split(x, y):
    # x, y: shape (n,). One feature, squared error.
    # Candidate thresholds: midpoints between consecutive DISTINCT sorted values of x.
    # A point goes left when x <= threshold.
    # gain = SSE(parent) - SSE(left) - SSE(right), where SSE(v) = sum((v - mean(v))**2)
    # Ties (gains within 1e-12): return the smallest threshold.
    # Fewer than 2 distinct values of x: return (None, 0.0).
    # return (threshold, gain) as two floats
    raise NotImplementedError


def fit_stump(X, y):
    # X: (n, d). Best (feature, threshold) over all columns by gain; ties: smallest feature index.
    # return {"feature": j, "threshold": t, "left": mean of y where X[:, j] <= t, "right": mean of the rest}
    # if no column can be split: {"feature": 0, "threshold": np.inf, "left": mean(y), "right": mean(y)}
    raise NotImplementedError


def predict_stump(stump, X):
    # shape (n,): stump["left"] where X[:, feature] <= threshold, else stump["right"]
    raise NotImplementedError


def gradient_boost(X, y, n_trees, lr):
    # squared error. F0 = mean(y) for every row.
    # repeat n_trees times: residuals r = y - F; stump = fit_stump(X, r); F += lr * predict_stump(stump, X)
    # return a function predict(Xnew) -> shape (len(Xnew),) = F0 + lr * sum of all stump predictions
    raise NotImplementedError
