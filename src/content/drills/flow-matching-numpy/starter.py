import numpy as np

# Convention (as in the Stable Diffusion 3 paper): t = 0 is data, t = 1 is noise.
#   x_t = (1 - t) * x0 + t * eps,   velocity v = d x_t / dt = eps - x0
# Sampling goes from t = 1 (pure noise) to t = 0 (data).


def interpolate(x0, eps, t):
    # x0, eps: arrays of the same shape (B, ...). t: a float, or an array of shape (B,) with one t per sample.
    # Return x_t = (1 - t) * x0 + t * eps. Broadcast t over all the other axes.
    raise NotImplementedError


def target_velocity(x0, eps):
    # The velocity the network must learn on the straight path. Same shape as x0.
    raise NotImplementedError


def fm_loss(v_pred, v_true):
    # Flow-matching loss: mean squared error over all elements. Return a float.
    raise NotImplementedError


def euler_sample(velocity_fn, x_init, n_steps):
    # Integrate dx/dt = velocity_fn(x, t) from t = 1 down to t = 0 with n_steps equal Euler steps.
    # Step i (i = 0 .. n_steps - 1) is at t_i = 1 - i / n_steps:  x <- x - (1 / n_steps) * velocity_fn(x, t_i)
    # velocity_fn takes (x, t) with t a Python float. Return x at t = 0.
    raise NotImplementedError


def patchify_video(latent, pt, ph, pw):
    # latent: (T, H, W, C) video latent. Cut it into non-overlapping pt x ph x pw spacetime patches.
    # Return (T/pt * H/ph * W/pw, pt*ph*pw*C): one row per token.
    # Token order: over the patch grid in (t, h, w) raster order (w changes fastest).
    # Inside a token: flatten the patch in (pt, ph, pw, C) order.
    # Raise ValueError if T, H or W is not divisible by its patch size.
    raise NotImplementedError
