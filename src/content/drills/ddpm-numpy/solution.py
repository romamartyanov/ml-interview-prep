import numpy as np

# Timesteps are 0-based: t = 0 … T-1. alpha_bars[t] is ᾱ after step t.
# Arrays x0, x_t, noise, eps have shape (B, ...) — a batch of images or vectors.


def linear_schedule(T, beta_start=1e-4, beta_end=0.02):
    betas = np.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return betas, alphas, alpha_bars


def _ab(t, alpha_bars, ndim):
    # ᾱ_t shaped to broadcast against a (B, ...) array: scalar for an int t, (B, 1, 1, …) for a (B,) array
    ab = np.asarray(alpha_bars)[np.asarray(t)]
    return ab.reshape(ab.shape + (1,) * (ndim - ab.ndim)) if ab.ndim else ab


def q_sample(x0, t, noise, alpha_bars):
    x0 = np.asarray(x0, dtype=float)
    ab = _ab(t, alpha_bars, x0.ndim)
    return np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * noise


def training_loss(eps_pred, noise):
    return float(np.mean((np.asarray(eps_pred) - np.asarray(noise)) ** 2))


def predict_x0(x_t, eps, t, alpha_bars):
    x_t = np.asarray(x_t, dtype=float)
    ab = _ab(t, alpha_bars, x_t.ndim)
    return (x_t - np.sqrt(1.0 - ab) * eps) / np.sqrt(ab)


def ddim_step(x_t, eps, t, t_prev, alpha_bars):
    x0_hat = predict_x0(x_t, eps, t, alpha_bars)
    ab_prev = 1.0 if t_prev < 0 else alpha_bars[t_prev]
    return np.sqrt(ab_prev) * x0_hat + np.sqrt(1.0 - ab_prev) * eps


def ddim_sample(eps_model, shape, steps, alpha_bars, rng):
    T = len(alpha_bars)
    ts = np.linspace(T - 1, 0, steps).round().astype(int)
    x = rng.standard_normal(shape)
    for i, t in enumerate(ts):
        t_prev = int(ts[i + 1]) if i + 1 < len(ts) else -1
        x = ddim_step(x, eps_model(x, int(t)), int(t), t_prev, alpha_bars)
    return x


# ---- given: an exact noise predictor for data ~ N(mu, sigma²) in every coordinate ----
def gaussian_oracle(mu, sigma, alpha_bars):
    def eps_model(x, t):
        ab = alpha_bars[t]
        return np.sqrt(1 - ab) * (x - np.sqrt(ab) * mu) / (ab * sigma**2 + 1 - ab)
    return eps_model
