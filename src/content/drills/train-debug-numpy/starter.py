import numpy as np

# Inputs may be Python lists or numpy arrays. Do not modify them.


def expected_initial_loss(class_counts):
    # class_counts[k] = number of training examples of class k (zeros allowed)
    # p_k = count_k / total; return float  -sum_k p_k * ln p_k  over classes with p_k > 0 (natural log)
    # balanced C classes -> ln C
    raise NotImplementedError


def numerical_grad(f, x, eps=1e-5):
    # f(x) -> float; x: float array of any shape
    # return an array g of the same shape:  g[i] = (f(x + eps*e_i) - f(x - eps*e_i)) / (2*eps)
    # do not change the caller's x (work on a copy, or restore every entry)
    raise NotImplementedError


def grad_check(f, grad_f, x, eps=1e-5):
    # a = grad_f(x) (analytic), n = numerical_grad(f, x, eps)
    # rel_i = |a_i - n_i| / max(|a_i|, |n_i|, 1e-8);  return float max_i rel_i
    raise NotImplementedError


def dead_fraction(acts):
    # acts: (N samples, U units) pre-activations (or ReLU outputs)
    # a unit is dead if its value is <= 0 for EVERY sample; return float share of dead units
    raise NotImplementedError


def first_nonfinite(values):
    # return the index (int) of the first NaN, +inf or -inf; -1 if all values are finite (or empty)
    raise NotImplementedError


def find_spikes(losses, window, k):
    # return a sorted list of int indices i that are spikes:
    #   1. a non-finite losses[i] is always a spike (even for i < window)
    #   2. otherwise, if i < window: not a spike
    #   3. otherwise take the FINITE values among losses[i-window:i]; if there are none: not a spike;
    #      med = their median, mad = median(|value - med|); spike if losses[i] > med + k * mad (strictly)
    #   earlier spikes stay in later windows (no exclusion)
    raise NotImplementedError


def token_mean_loss(loss_sums, token_counts):
    # micro-batch m: loss_sums[m] = summed token loss, token_counts[m] = number of non-ignored tokens
    # per_token = sum(loss_sums) / sum(token_counts)                       (one big batch)
    # mean_of_means = mean over micro-batches WITH tokens of loss_sums[m] / token_counts[m]
    # if sum(token_counts) == 0: return (nan, nan); return floats (per_token, mean_of_means)
    raise NotImplementedError
