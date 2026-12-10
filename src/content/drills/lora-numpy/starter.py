import numpy as np

# Convention (same as torch.nn.Linear):
#   W: (d_out, d_in), frozen.  x: (..., d_in).  y: (..., d_out).
#   A: (r, d_in), B: (d_out, r), scale = alpha / r.
#   y = x @ W.T + scale * (x @ A.T) @ B.T


class LoRALinear:
    def __init__(self, W, r, alpha, rng=None):
        # keep W (as a float array), r, alpha and scale = alpha / r
        # A: small random numbers, shape (r, d_in); B: zeros, shape (d_out, r)
        # self.merged = False
        raise NotImplementedError

    def forward(self, x):
        # base output + scaled low-rank update; if merged, W already holds the update
        raise NotImplementedError

    def num_trainable_params(self):
        # only A and B are trained
        raise NotImplementedError

    def merge(self):
        # W += scale * B @ A, in place; calling it twice must not add the update twice
        raise NotImplementedError

    def unmerge(self):
        # undo merge(); does nothing if not merged
        raise NotImplementedError

    def backward(self, x, grad_y):
        # x: (n, d_in), grad_y = dL/dy: (n, d_out), layer not merged
        # return (dx, dA, dB) with the shapes of x, A and B; W is frozen, so no dW
        raise NotImplementedError
