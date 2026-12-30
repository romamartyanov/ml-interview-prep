import numpy as np


def expected_initial_loss(class_counts):
    c = np.asarray(class_counts, dtype=float)
    p = c[c > 0] / c.sum()                       # class frequencies; empty classes add nothing (0 · ln 0 = 0)
    return float(-(p * np.log(p)).sum())         # entropy of the prior; ln C when balanced


def numerical_grad(f, x, eps=1e-5):
    x = np.array(x, dtype=float)                 # a private copy: the caller's array is never touched
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        up = f(x)
        x[i] = old - eps
        down = f(x)
        x[i] = old                               # restore before the next coordinate
        g[i] = (up - down) / (2 * eps)           # central difference: error O(eps²)
    return g


def grad_check(f, grad_f, x, eps=1e-5):
    x = np.array(x, dtype=float)
    a = np.asarray(grad_f(x.copy()), dtype=float)
    n = numerical_grad(f, x, eps)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(n)), 1e-8)   # guard: tiny gradients are compared absolutely
    return float((np.abs(a - n) / denom).max())


def dead_fraction(acts):
    a = np.asarray(acts, dtype=float)            # (N samples, U units): pre-activations or ReLU outputs
    dead = (a <= 0).all(axis=0)                  # off for EVERY sample in the batch
    return float(dead.mean())


def first_nonfinite(values):
    bad = np.flatnonzero(~np.isfinite(np.asarray(values, dtype=float)))
    return int(bad[0]) if bad.size else -1


def find_spikes(losses, window, k):
    v = np.asarray(losses, dtype=float)
    out = []
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            out.append(i)                        # NaN / Inf is always a spike, even in the first window
            continue
        if i < window:
            continue                             # not enough history yet
        prev = v[i - window:i]
        prev = prev[np.isfinite(prev)]           # ignore non-finite history
        if prev.size == 0:
            continue
        med = np.median(prev)
        mad = np.median(np.abs(prev - med))
        if v[i] > med + k * mad:                 # strictly above; with MAD = 0 any rise counts
            out.append(i)
    return out


def token_mean_loss(loss_sums, token_counts):
    s = np.asarray(loss_sums, dtype=float)
    n = np.asarray(token_counts, dtype=float)
    if n.sum() == 0:
        return float("nan"), float("nan")
    per_token = s.sum() / n.sum()                # what one big batch would give
    keep = n > 0
    mean_of_means = (s[keep] / n[keep]).mean()   # what loss.mean() / K per micro-batch gives
    return float(per_token), float(mean_of_means)
