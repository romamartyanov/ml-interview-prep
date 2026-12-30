import numpy as np


def log_softmax(logits):
    x = np.asarray(logits, dtype=float)
    m = np.max(x, axis=-1, keepdims=True)
    s = x - m
    return s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))


def cross_entropy(logits, targets):
    lp = log_softmax(logits)
    n = lp.shape[0]
    return -np.mean(lp[np.arange(n), targets])


def cross_entropy_grad(logits, targets):
    p = np.exp(log_softmax(logits))
    n = p.shape[0]
    p[np.arange(n), targets] -= 1.0
    return p / n


def bce_with_logits(z, y):
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))


def huber(pred, target, delta=1.0):
    r = np.abs(np.asarray(pred, dtype=float) - np.asarray(target, dtype=float))
    return np.mean(np.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta)))


def focal_loss(logits, y, gamma=2.0, alpha=0.25):
    z, y = np.asarray(logits, dtype=float), np.asarray(y, dtype=float)
    ce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))  # per-element BCE = -log p_t
    p_t = np.exp(-ce)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return np.mean(alpha_t * (1 - p_t) ** gamma * ce)
