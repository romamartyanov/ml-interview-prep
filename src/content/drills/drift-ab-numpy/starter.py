import math
from statistics import NormalDist

import numpy as np

# numpy + the Python standard library only (math, statistics). Inputs may be Python lists or numpy arrays.
# Do not modify them.


def psi(ref, cur, n_bins=10, eps=1e-4):
    """Population stability index of cur against ref. Return a float.

    - inner bin edges: np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1] (numpy's default linear method),
      with duplicates merged by np.unique, so many ties give fewer bins
    - bins are (-inf, e1), [e1, e2), ..., [e_last, +inf): np.searchsorted(edges, values, side="right")
    - shares r (ref) and c (cur) per bin; floor both at eps with np.maximum, do not renormalise
    - PSI = sum((c - r) * ln(c / r))
    - ValueError if ref or cur is empty
    """
    raise NotImplementedError


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic D = max over x of |F_a(x) - F_b(x)|, where F is the empirical CDF
    (the share of values <= x). It is enough to check x at every observed value. ValueError if a or b is empty."""
    raise NotImplementedError


def srm_pvalue(n_a, n_b, expected_ratio=0.5):
    """p-value of the chi-square test (1 degree of freedom) that the split n_a : n_b fits the plan.

    - expected_ratio is the planned share of A; expected counts N * ratio and N * (1 - ratio)
    - chi2 = sum((observed - expected) ** 2 / expected); with 1 degree of freedom p = math.erfc(math.sqrt(chi2 / 2))
    - ValueError for negative counts, a zero total, or expected_ratio outside (0, 1)
    """
    raise NotImplementedError


def sample_size_proportions(p, mde_abs, alpha=0.05, power=0.8):
    """Users per arm (an int, rounded up) to detect p -> p + mde_abs with a two-sided test, equal arms.

    - z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    - n = z**2 * (p * (1 - p) + p2 * (1 - p2)) / mde_abs**2 with p2 = p + mde_abs (unpooled variance)
    - ValueError if mde_abs == 0 or p or p2 is outside (0, 1)
    """
    raise NotImplementedError


def cuped(y, x):
    """CUPED. Return (y_adj, theta).

    - theta = cov(y, x) / var(x), both with ddof = 1
    - y_adj = y - theta * (x - mean(x))
    - ValueError if y and x have different lengths (or fewer than 2 values), or x is constant
    """
    raise NotImplementedError
