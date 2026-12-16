import numpy as np

# Convention (as in the Stable Diffusion 3 paper): t = 0 is data, t = 1 is noise.
#   x_t = (1 - t) * x0 + t * eps,   velocity v = d x_t / dt = eps - x0
# Sampling goes from t = 1 (pure noise) to t = 0 (data).


def interpolate(x0, eps, t):
    x0, eps = np.asarray(x0, dtype=float), np.asarray(eps, dtype=float)
    t = np.asarray(t, dtype=float)
    t = t.reshape(t.shape + (1,) * (x0.ndim - t.ndim))  # (B,) -> (B, 1, 1, ...)
    return (1 - t) * x0 + t * eps


def target_velocity(x0, eps):
    return np.asarray(eps, dtype=float) - np.asarray(x0, dtype=float)


def fm_loss(v_pred, v_true):
    d = np.asarray(v_pred, dtype=float) - np.asarray(v_true, dtype=float)
    return float(np.mean(d ** 2))


def euler_sample(velocity_fn, x_init, n_steps):
    x = np.array(x_init, dtype=float)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = 1.0 - i * dt
        x = x - dt * velocity_fn(x, t)
    return x


def patchify_video(latent, pt, ph, pw):
    T, H, W, C = latent.shape
    if T % pt or H % ph or W % pw:
        raise ValueError(f"({T}, {H}, {W}) is not divisible by ({pt}, {ph}, {pw})")
    x = latent.reshape(T // pt, pt, H // ph, ph, W // pw, pw, C)
    x = x.transpose(0, 2, 4, 1, 3, 5, 6)  # grid axes first, then (pt, ph, pw, C)
    return x.reshape(-1, pt * ph * pw * C)
