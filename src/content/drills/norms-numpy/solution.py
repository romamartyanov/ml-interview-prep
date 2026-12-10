import numpy as np


def batchnorm_forward(x, gamma, beta, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    x = np.asarray(x, dtype=float)
    axes = (0,) + tuple(range(2, x.ndim))              # every axis except channels
    shape = (1, -1) + (1,) * (x.ndim - 2)              # (C,) -> broadcastable to x
    if training:
        n = x.size // x.shape[1]                       # values per channel: N * H * W
        if n < 2:
            raise ValueError("BatchNorm needs more than 1 value per channel in training")
        mean = x.mean(axis=axes)
        var = ((x - mean.reshape(shape)) ** 2).mean(axis=axes)   # two-pass: subtract the mean first
        new_rm = (1 - momentum) * running_mean + momentum * mean
        new_rv = (1 - momentum) * running_var + momentum * var * n / (n - 1)   # unbiased for the running stat
    else:
        mean, var = np.asarray(running_mean, dtype=float), np.asarray(running_var, dtype=float)
        new_rm, new_rv = mean.copy(), var.copy()
    x_hat = (x - mean.reshape(shape)) / np.sqrt(var.reshape(shape) + eps)
    return gamma.reshape(shape) * x_hat + beta.reshape(shape), new_rm, new_rv


def layernorm_forward(x, gamma, beta, eps=1e-5):
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def rmsnorm_forward(x, weight, eps=1e-6):
    x = np.asarray(x, dtype=float)
    ms = (x ** 2).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight
