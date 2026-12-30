import numpy as np


def l2_normalize(x, eps=1e-8):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def clip_logits(img, txt, temperature):
    return l2_normalize(img) @ l2_normalize(txt).T / temperature


def _log_softmax(z, axis):
    m = np.max(z, axis=axis, keepdims=True)
    return z - m - np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))


def clip_loss(img, txt, temperature):
    logits = clip_logits(img, txt, temperature)
    loss_i2t = -np.mean(np.diag(_log_softmax(logits, axis=1)))   # each image picks its text
    loss_t2i = -np.mean(np.diag(_log_softmax(logits, axis=0)))   # each text picks its image
    return (loss_i2t + loss_t2i) / 2


def _log_sigmoid(z):
    # log σ(z) = -log(1 + e^{-z}) = min(z, 0) - log1p(e^{-|z|})
    return np.minimum(z, 0) - np.log1p(np.exp(-np.abs(z)))


def sigmoid_loss(img, txt, t, b):
    n = img.shape[0]
    logits = t * (l2_normalize(img) @ l2_normalize(txt).T) + b
    labels = 2 * np.eye(n) - 1
    return -np.mean(_log_sigmoid(labels * logits))


def zero_shot_predict(img, class_txt):
    return np.argmax(l2_normalize(img) @ l2_normalize(class_txt).T, axis=1)
