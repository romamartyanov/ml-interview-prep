import numpy as np


def dropout_forward(x, p, rng, train=True):
    # inverted dropout; p is the DROP probability (PyTorch convention)
    # draw u = rng.random(x.shape) once and keep the units where u >= p
    # return (out, mask): mask is the 0/1 keep mask with the shape of x; out = x * mask / (1 - p)
    # train=False: return (x, None)
    raise NotImplementedError


def dropout_backward(dout, mask, p):
    # gradient of the loss w.r.t. the dropout input, given dout = gradient w.r.t. its output
    # mask is None when the forward pass ran with train=False
    raise NotImplementedError


def sgd_step_l2(w, grad, lr, lam):
    # SGD on loss + (lam / 2) * sum(w**2): the penalty goes into the gradient
    # return a NEW array; do not change w in place
    raise NotImplementedError


def sgd_step_decoupled(w, grad, lr, lam):
    # weight decay applied to the weights directly: shrink by (1 - lr * lam), then the plain SGD step
    raise NotImplementedError


def label_smoothing_targets(y, n_classes, eps):
    # y: integer labels, shape (N,). Return (N, n_classes) targets:
    # eps / K on every class (the true one included) plus (1 - eps) on the true class
    raise NotImplementedError


def smoothed_cross_entropy(logits, y, eps):
    # mean over the batch of  -sum_k q_k * log_softmax(logits)_k  with q from label_smoothing_targets
    # must stay finite for logits like 1000
    raise NotImplementedError


def mixup_batch(x, y_onehot, lam, perm):
    # mix every example i with example perm[i] of the same batch, inputs and labels with the same lam
    # x can have any shape (B, ...); return (x_mix, y_mix)
    raise NotImplementedError


def early_stopping_epoch(val_losses, patience):
    # epochs are counted from 0. An epoch improves only if its loss is STRICTLY below the best so far.
    # stop = the first epoch e with e - best >= patience; if that never happens, stop = the last epoch.
    # return (best, stop)
    raise NotImplementedError
