import math
from statistics import NormalDist

import numpy as np

# numpy + the Python standard library only (math, statistics). Inputs may be Python lists or numpy arrays.
# Do not modify them.


def psi(ref, cur, n_bins=10, eps=1e-4):
    """Population stability index of cur against ref, on quantile bins of ref."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("ref and cur must not be empty")
    if n_bins < 1 or eps <= 0:
        raise ValueError("n_bins must be >= 1 and eps > 0")
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    k = len(inner) + 1
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=k) / ref.size
    c = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=k) / cur.size
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic D = max |F_a(x) - F_b(x)|."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    if a.size == 0 or b.size == 0:
        raise ValueError("a and b must not be empty")
    pts = np.concatenate([a, b])
    fa = np.searchsorted(a, pts, side="right") / a.size
    fb = np.searchsorted(b, pts, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def srm_pvalue(n_a, n_b, expected_ratio=0.5):
    """Chi-square test (1 degree of freedom) of the observed split against the planned share of A."""
    if n_a < 0 or n_b < 0 or n_a + n_b == 0:
        raise ValueError("counts must be >= 0 with a positive total")
    if not 0 < expected_ratio < 1:
        raise ValueError("expected_ratio must be in (0, 1)")
    n = n_a + n_b
    e_a, e_b = n * expected_ratio, n * (1 - expected_ratio)
    chi2 = (n_a - e_a) ** 2 / e_a + (n_b - e_b) ** 2 / e_b
    return math.erfc(math.sqrt(chi2 / 2))


def sample_size_proportions(p, mde_abs, alpha=0.05, power=0.8):
    """Users per arm for a two-sided test of p -> p + mde_abs (normal approximation, unpooled variance), rounded up."""
    p2 = p + mde_abs
    if not (0 < p < 1 and 0 < p2 < 1) or mde_abs == 0:
        raise ValueError("need 0 < p < 1, 0 < p + mde_abs < 1 and mde_abs != 0")
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be in (0, 1)")
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil(z**2 * (p * (1 - p) + p2 * (1 - p2)) / mde_abs**2)


def cuped(y, x):
    """CUPED: y_adj = y - theta * (x - mean(x)), theta = cov(y, x) / var(x) (both with ddof = 1)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != x.shape or y.ndim != 1 or y.size < 2:
        raise ValueError("y and x must be 1-D, the same length, at least 2 values")
    vx = np.var(x, ddof=1)
    if vx == 0:
        raise ValueError("x has zero variance")
    theta = float(np.cov(y, x, ddof=1)[0, 1] / vx)
    return y - theta * (x - x.mean()), theta
