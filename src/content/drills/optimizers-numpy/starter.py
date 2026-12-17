import numpy as np

# All arrays are float numpy arrays of the same shape. Return NEW arrays; do not modify inputs in place.
# Conventions follow PyTorch (torch.optim.SGD, Adam, AdamW; torch.nn.utils.clip_grad_norm_).


def sgd_momentum_step(w, g, buf, lr, momentum=0.9):
    # buf = momentum * buf + g ;  w = w - lr * buf   (PyTorch style: no (1 - momentum) factor)
    # returns (new_w, new_buf)
    raise NotImplementedError


def adam_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
    # t is the step number, starting at 1 for the first update
    # weight_decay here is classic L2: add weight_decay * w to the gradient before the moments
    # m, v: first and second moment; use bias-corrected m_hat, v_hat; eps goes OUTSIDE the square root
    # returns (new_w, new_m, new_v)
    raise NotImplementedError


def adamw_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
    # decoupled weight decay: shrink the weight by (1 - lr * weight_decay), then do a plain Adam step
    # the decay must NOT go into m or v
    # returns (new_w, new_m, new_v)
    raise NotImplementedError


def clip_by_global_norm(grads, max_norm):
    # grads: a list of arrays (one per parameter tensor)
    # total_norm = sqrt(sum of squares of ALL entries of ALL arrays)
    # scale = min(1, max_norm / (total_norm + 1e-6)); multiply every array by scale
    # returns (list_of_clipped_arrays, total_norm)
    raise NotImplementedError


def cosine_with_warmup(step, warmup, total, peak, min_lr=0.0):
    # step < warmup: linear from 0 to peak: peak * step / warmup
    # then cosine from peak (at step = warmup) down to min_lr (at step = total); stay at min_lr after total
    raise NotImplementedError
