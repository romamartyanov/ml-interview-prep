import numpy as np

# BatchNorm input x: (N, C) or (N, C, H, W). gamma, beta, running_mean, running_var: (C,).
# Running stats follow PyTorch: running = (1 - momentum) * running + momentum * batch_stat,
# and the running variance uses the UNBIASED batch variance (divide by n - 1).


def batchnorm_forward(x, gamma, beta, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    # returns (out, new_running_mean, new_running_var); do not modify the inputs in place
    # training: normalise with this batch's mean and BIASED variance (divide by n), per channel
    #           raise ValueError if a channel has fewer than 2 values (n = N * H * W < 2)
    # eval:     normalise with running_mean / running_var; return the running stats unchanged
    raise NotImplementedError


def layernorm_forward(x, gamma, beta, eps=1e-5):
    # normalise over the LAST dimension; gamma, beta: (D,); any number of leading dimensions
    raise NotImplementedError


def rmsnorm_forward(x, weight, eps=1e-6):
    # x / sqrt(mean(x**2 over the last dimension) + eps) * weight; no mean subtraction, no bias
    raise NotImplementedError
