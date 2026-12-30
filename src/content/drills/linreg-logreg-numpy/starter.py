import numpy as np


def ridge_fit(X, y, lam):
    # closed form for  sum((y - X @ w - b)**2) + lam * sum(w**2); the bias b is NOT penalised
    # return (w, b): w has shape (d,), b is a float
    raise NotImplementedError


def predict_linear(X, w, b):
    raise NotImplementedError


def sigmoid(z):
    # numerically stable: no overflow warning for z = -1000 or z = 1000
    raise NotImplementedError


def log_loss(X, y, w, b, lam=0.0):
    # mean binary cross-entropy of sigmoid(X @ w + b) against y in {0, 1}, plus (lam / 2) * sum(w**2)
    # work with logits so it stays finite for huge |z|; the bias b is NOT penalised
    raise NotImplementedError


def logreg_fit(X, y, lr=0.1, steps=1000, lam=0.0):
    # full-batch gradient descent on log_loss, starting from w = 0, b = 0; return (w, b)
    raise NotImplementedError


def predict_proba(X, w, b):
    raise NotImplementedError
