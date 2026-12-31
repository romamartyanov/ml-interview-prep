import numpy as np


def dropout_forward(x, p, rng, train=True):
    if not train:
        return x, None
    mask = (rng.random(x.shape) >= p).astype(float)
    return x * mask / (1.0 - p), mask


def dropout_backward(dout, mask, p):
    if mask is None:
        return dout
    return dout * mask / (1.0 - p)


def sgd_step_l2(w, grad, lr, lam):
    return w - lr * (grad + lam * w)


def sgd_step_decoupled(w, grad, lr, lam):
    return (1.0 - lr * lam) * w - lr * grad


def label_smoothing_targets(y, n_classes, eps):
    y = np.asarray(y)
    q = np.full((len(y), n_classes), eps / n_classes)
    q[np.arange(len(y)), y] += 1.0 - eps
    return q


def smoothed_cross_entropy(logits, y, eps):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    q = label_smoothing_targets(y, logits.shape[1], eps)
    return float(-(q * logp).sum(axis=1).mean())


def mixup_batch(x, y_onehot, lam, perm):
    return lam * x + (1.0 - lam) * x[perm], lam * y_onehot + (1.0 - lam) * y_onehot[perm]


def early_stopping_epoch(val_losses, patience):
    best, best_val = 0, val_losses[0]
    for e in range(1, len(val_losses)):
        if val_losses[e] < best_val:
            best, best_val = e, val_losses[e]
        if e - best >= patience:
            return best, e
    return best, len(val_losses) - 1
