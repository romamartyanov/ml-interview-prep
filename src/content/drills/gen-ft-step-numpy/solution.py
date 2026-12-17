import numpy as np


def _ab(t, alpha_bars, ndim):
    """ᾱ_t shaped (B, 1, 1, …) so it broadcasts over a (B, ...) batch; a scalar for an int t."""
    ab = np.asarray(alpha_bars, dtype=float)[np.asarray(t)]
    if np.ndim(ab) == 0:
        return float(ab)
    return ab.reshape(ab.shape + (1,) * (ndim - 1))


def v_target(x0, noise, t, alpha_bars):
    x0, noise = np.asarray(x0, dtype=float), np.asarray(noise, dtype=float)
    ab = _ab(t, alpha_bars, x0.ndim)
    return np.sqrt(ab) * noise - np.sqrt(1 - ab) * x0


def min_snr_weights(t, alpha_bars, gamma=5.0, prediction="epsilon"):
    ab = np.asarray(alpha_bars, dtype=float)[np.asarray(t)]
    snr = ab / (1 - ab)
    clipped = np.minimum(snr, gamma)
    if prediction == "epsilon":
        return clipped / snr
    if prediction == "v_prediction":
        return clipped / (snr + 1)
    raise ValueError(f"unknown prediction type {prediction!r}")


def dreambooth_loss(pred, target, prior_weight=1.0, weights=None):
    pred, target = np.asarray(pred, dtype=float), np.asarray(target, dtype=float)
    B = pred.shape[0]
    if B % 2:
        raise ValueError("batch must hold instance and class halves")
    per = ((pred - target) ** 2).reshape(B, -1).mean(axis=1)
    if weights is not None:
        per = per * np.asarray(weights, dtype=float)
    inst, prior = float(per[: B // 2].mean()), float(per[B // 2:].mean())
    return inst + prior_weight * prior, inst, prior


def textual_inversion_step(emb, grad, new_ids, lr):
    out = np.array(emb, dtype=float, copy=True)
    ids = list(new_ids)
    out[ids] -= lr * np.asarray(grad, dtype=float)[ids]
    return out


def _delta(lora, s):
    A, B = np.asarray(lora["A"], dtype=float), np.asarray(lora["B"], dtype=float)
    return s * (lora["alpha"] / A.shape[0]) * (B @ A)


def merge_loras(W, loras, strengths):
    out = np.array(W, dtype=float, copy=True)
    for lora, s in zip(loras, strengths):
        out += _delta(lora, s)
    return out


def unmerge_loras(W_merged, loras, strengths):
    out = np.array(W_merged, dtype=float, copy=True)
    for lora, s in zip(loras, strengths):
        out -= _delta(lora, s)
    return out
