import numpy as np


def ridge_fit(X, y, lam):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    # Centre X and y: then the bias drops out of the problem, and only w is penalised.
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    d = X.shape[1]
    # Normal equations (Xc^T Xc + lam I) w = Xc^T yc. Use solve, never inv.
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    b = y_mean - x_mean @ w
    return w, float(b)


def predict_linear(X, w, b):
    return np.asarray(X, dtype=float) @ w + b


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))  # always in (0, 1]: never overflows
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def log_loss(X, y, w, b, lam=0.0):
    y = np.asarray(y, dtype=float)
    z = predict_linear(X, w, b)
    # -[y log s(z) + (1 - y) log(1 - s(z))] = max(z, 0) - z*y + log(1 + exp(-|z|))
    bce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(bce.mean() + 0.5 * lam * np.dot(w, w))


def logreg_fit(X, y, lr=0.1, steps=1000, lam=0.0):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        err = sigmoid(X @ w + b) - y  # (p - y)
        grad_w = X.T @ err / n + lam * w
        grad_b = err.mean()  # no penalty on the bias
        w = w - lr * grad_w
        b = b - lr * grad_b
    return w, float(b)


def predict_proba(X, w, b):
    return sigmoid(predict_linear(X, w, b))
