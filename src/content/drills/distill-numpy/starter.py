import numpy as np

# numpy only. Logits are rows: shape (N, K) for N examples and K classes; labels have shape (N,).
# Work in float64. Return NEW arrays; do not modify inputs in place.


def softmax_t(logits, T=1.0):
    # softmax of logits / T along the LAST axis, numerically stable (subtract the row max first)
    # works for 1-D (K,) and 2-D (N, K) input; T <= 0 raises ValueError
    raise NotImplementedError


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    # Hinton loss, averaged over the N rows (a float):
    #   alpha * CE(labels, softmax_t(student, 1))  +  (1 - alpha) * T**2 * KL(softmax_t(teacher, T) || softmax_t(student, T))
    # alpha is the weight of the HARD-label term; the KL is the forward KL (teacher first)
    raise NotImplementedError


def kd_grad(student_logits, teacher_logits, labels, T, alpha):
    # gradient of kd_loss with respect to student_logits, shape (N, K)
    # (remember the loss is a mean over rows)
    raise NotImplementedError


def forward_kl(p, q, eps=1e-12):
    # KL(p || q) = sum p * (log p - log q) along the last axis, with p and q clipped to [eps, 1] inside the logs
    # p = teacher, q = student; returns a float for 1-D input, an (N,) array for (N, K) input
    raise NotImplementedError


def reverse_kl(p, q, eps=1e-12):
    # KL(q || p): the same arguments (p = teacher, q = student), the other direction
    raise NotImplementedError


def magnitude_prune(w, sparsity):
    # global unstructured pruning. w: one array, or a list of arrays (layers) -- ONE threshold over all of them.
    # set exactly k = round(sparsity * total_size) entries to 0: the k smallest |w|.
    # ties: among equal |w|, prune the one that comes FIRST in flat order
    #       (layers in list order, each flattened in C order)
    # sparsity outside [0, 1] raises ValueError. Return the same structure (array or list) with new arrays.
    raise NotImplementedError


def prune_2_4(w):
    # 2:4 sparsity: in every group of 4 consecutive entries along the LAST axis keep the 2 largest |w|, zero the other 2
    # ties: among equal |w|, keep the LOWER index in the group
    # last axis not divisible by 4 raises ValueError. Returns a new array of the same shape.
    raise NotImplementedError
