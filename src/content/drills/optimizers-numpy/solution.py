import numpy as np


def sgd_momentum_step(w, g, buf, lr, momentum=0.9):
    buf = momentum * buf + g
    return w - lr * buf, buf


def adam_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
    g = g + weight_decay * w                      # L2 penalty: goes through the moments
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat = m / (1 - beta1 ** t)                  # bias correction: m and v start at 0
    v_hat = v / (1 - beta2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def adamw_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
    w = w * (1 - lr * weight_decay)               # decoupled: acts on the weight, not on the gradient
    return adam_step(w, g, m, v, t, lr, beta1, beta2, eps, weight_decay=0.0)


def clip_by_global_norm(grads, max_norm):
    total = float(np.sqrt(sum(float(np.sum(np.square(g))) for g in grads)))
    scale = min(1.0, max_norm / (total + 1e-6))
    return [g * scale for g in grads], total


def cosine_with_warmup(step, warmup, total, peak, min_lr=0.0):
    if step < warmup:
        return peak * step / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + (peak - min_lr) * 0.5 * (1 + np.cos(np.pi * p))
