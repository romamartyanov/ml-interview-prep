import numpy as np

# numpy only. Logits are rows: shape (N, K) for N examples and K classes; labels have shape (N,).
# Work in float64. Return NEW arrays; do not modify inputs in place.


def softmax_t(logits, T=1.0):
    if T <= 0:
        raise ValueError("T must be > 0")
    z = np.asarray(logits, dtype=float) / T
    z = z - z.max(axis=-1, keepdims=True)  # stability: exp of at most 0
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _log_softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    s, t = np.asarray(student_logits, dtype=float), np.asarray(teacher_logits, dtype=float)
    y = np.asarray(labels)
    n = s.shape[0]
    ce = -_log_softmax(s)[np.arange(n), y].mean()  # hard term at T = 1
    log_ps, log_pt = _log_softmax(s, T), _log_softmax(t, T)
    kl = (np.exp(log_pt) * (log_pt - log_ps)).sum(axis=-1).mean()  # KL(teacher || student) at T
    return float(alpha * ce + (1 - alpha) * T * T * kl)


def kd_grad(student_logits, teacher_logits, labels, T, alpha):
    s = np.asarray(student_logits, dtype=float)
    n = s.shape[0]
    hard = softmax_t(s, 1.0)
    hard[np.arange(n), np.asarray(labels)] -= 1.0  # d CE / d z = p - onehot
    soft = softmax_t(s, T) - softmax_t(teacher_logits, T)  # d KL / d z = (p_S - p_T) / T; times T^2 gives T * (...)
    return (alpha * hard + (1 - alpha) * T * soft) / n


def forward_kl(p, q, eps=1e-12):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    out = (p * (np.log(np.clip(p, eps, 1.0)) - np.log(np.clip(q, eps, 1.0)))).sum(axis=-1)
    return float(out) if out.ndim == 0 else out


def reverse_kl(p, q, eps=1e-12):
    return forward_kl(q, p, eps)


def magnitude_prune(w, sparsity):
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError("sparsity must be in [0, 1]")
    single = not isinstance(w, (list, tuple))
    layers = [np.asarray(w, dtype=float)] if single else [np.asarray(a, dtype=float) for a in w]
    flat = np.concatenate([a.ravel() for a in layers])
    k = int(round(sparsity * flat.size))
    order = np.argsort(np.abs(flat), kind="stable")  # stable: equal |w| keep flat order
    flat = flat.copy()
    flat[order[:k]] = 0.0
    out, start = [], 0
    for a in layers:
        out.append(flat[start:start + a.size].reshape(a.shape))
        start += a.size
    return out[0] if single else out


def prune_2_4(w):
    w = np.asarray(w, dtype=float)
    if w.shape[-1] % 4:
        raise ValueError("last axis must be divisible by 4")
    g = w.reshape(-1, 4)
    order = np.argsort(-np.abs(g), axis=1, kind="stable")  # largest first; ties keep the lower index
    keep = np.zeros_like(g, dtype=bool)
    np.put_along_axis(keep, order[:, :2], True, axis=1)
    return np.where(keep, g, 0.0).reshape(w.shape)
