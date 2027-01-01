import numpy as np

# numpy only. Work in float64. Return NEW arrays; do not modify inputs in place.


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _log_softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def dino_loss(student_logits, teacher_logits, center, tau_s=0.1, tau_t=0.04):
    s = np.asarray(student_logits, dtype=float)
    t = np.asarray(teacher_logits, dtype=float)
    c = np.asarray(center, dtype=float)
    p_t = _softmax((t - c) / tau_t)          # (V_t, B, K); no gradient flows here in real training
    log_p_s = _log_softmax(s / tau_s)        # (V_s, B, K)
    total, n_terms = 0.0, 0
    for i in range(p_t.shape[0]):
        for v in range(log_p_s.shape[0]):
            if v == i:                       # same view: skip
                continue
            total += float((-(p_t[i] * log_p_s[v]).sum(axis=-1)).mean())
            n_terms += 1
    return total / n_terms


def update_center(center, teacher_logits, m=0.9):
    c = np.asarray(center, dtype=float)
    t = np.asarray(teacher_logits, dtype=float).reshape(-1, c.shape[-1])
    return m * c + (1 - m) * t.mean(axis=0)


def ema_update(teacher, student, m=0.996):
    return {k: m * np.asarray(teacher[k], dtype=float) + (1 - m) * np.asarray(student[k], dtype=float) for k in teacher}


def vicreg_loss(z_a, z_b, lam=25.0, mu=25.0, nu=1.0, eps=1e-4, gamma=1.0):
    za, zb = np.asarray(z_a, dtype=float), np.asarray(z_b, dtype=float)
    n, d = za.shape
    inv = ((za - zb) ** 2).mean()            # mean over all n*d entries, like F.mse_loss

    def var(z):
        std = np.sqrt(z.var(axis=0, ddof=1) + eps)
        return np.maximum(0.0, gamma - std).mean()

    def cov(z):
        zc = z - z.mean(axis=0)
        C = zc.T @ zc / (n - 1)
        off = C - np.diag(np.diag(C))
        return (off ** 2).sum() / d

    return float(lam * inv + mu * (var(za) + var(zb)) + nu * (cov(za) + cov(zb)))


def random_masking(n_patches, ratio, rng):
    if not (0.0 <= ratio < 1.0):
        raise ValueError("ratio must be in [0, 1)")
    len_keep = int(n_patches * (1 - ratio))
    noise = rng.random(n_patches)
    ids_shuffle = np.argsort(noise, kind="stable")
    ids_restore = np.argsort(ids_shuffle, kind="stable")
    ids_keep = ids_shuffle[:len_keep]
    mask = np.ones(n_patches)
    mask[:len_keep] = 0
    mask = mask[ids_restore]
    return ids_keep, mask, ids_restore


def effective_rank(Z, eps=1e-12):
    s = np.linalg.svd(np.asarray(Z, dtype=float), compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


def knn_predict(train_feats, train_labels, test_feats, k=20, T=0.07, n_classes=None):
    tr = np.asarray(train_feats, dtype=float)
    te = np.asarray(test_feats, dtype=float)
    y = np.asarray(train_labels)
    if k < 1 or k > tr.shape[0]:
        raise ValueError("k must be between 1 and the number of training samples")
    if n_classes is None:
        n_classes = int(y.max()) + 1
    tr = tr / np.linalg.norm(tr, axis=1, keepdims=True)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)
    sims = te @ tr.T                                   # (N_test, N_train) cosine similarities
    idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    w = np.exp(np.take_along_axis(sims, idx, axis=1) / T)
    scores = np.zeros((te.shape[0], n_classes))
    for i in range(te.shape[0]):
        np.add.at(scores[i], y[idx[i]], w[i])
    return scores.argmax(axis=1)                       # ties: the lowest class index
