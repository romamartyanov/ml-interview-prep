import math

import numpy as np


def latency_percentiles(samples, ps=(50, 95, 99)):
    x = np.sort(np.asarray(samples, dtype=float).ravel())    # sorted copy: the input is not touched
    n = len(x)
    if n == 0:
        raise ValueError("no samples")
    out = {}
    for p in ps:
        if not 0 <= p <= 100:
            raise ValueError(f"percentile {p} is outside [0, 100]")
        rank = max(1, math.ceil(p * n / 100))                # multiply first: p / 100 * n can land just above an integer
        out[p] = float(x[rank - 1])
    return out


def fanout_slow_prob(p_slow, n):
    if not 0 <= p_slow <= 1 or n < 0:
        raise ValueError("need 0 <= p_slow <= 1 and n >= 0")
    return 1.0 - (1.0 - p_slow) ** n


def max_fanout(p_slow, target):
    if not 0 <= p_slow <= 1 or not 0 <= target <= 1:
        raise ValueError("need 0 <= p_slow <= 1 and 0 <= target <= 1")
    if p_slow == 0 or target == 1:
        return math.inf                                      # never too slow: any fan-out is fine
    if p_slow == 1:
        return 0                                             # one backend is already always slow
    n = max(0, math.floor(math.log1p(-target) / math.log1p(-p_slow)))
    while fanout_slow_prob(p_slow, n + 1) <= target:         # fix floating-point off-by-one at the boundary
        n += 1
    while n > 0 and fanout_slow_prob(p_slow, n) > target:
        n -= 1
    return n


def _erlang_b(c, a):
    # Erlang B by the standard recursion B(k) = a B(k-1) / (k + a B(k-1)), B(0) = 1: no factorials, no overflow
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def mmc_wait(lam, mu, c):
    if lam <= 0 or mu <= 0:
        raise ValueError("arrival rate and service rate must be positive")
    if int(c) != c or c < 1:
        raise ValueError("c must be a positive integer")
    c = int(c)
    a = lam / mu                                             # offered load: busy servers needed on average
    rho = a / c
    if rho >= 1:
        raise ValueError(f"utilisation {rho:.3f} >= 1: the queue grows without limit")
    b = _erlang_b(c, a)
    p_wait = b / (1.0 - rho * (1.0 - b))                     # Erlang C from Erlang B
    wq = p_wait / (c * mu - lam)
    w = wq + 1.0 / mu
    return {"rho": rho, "p_wait": p_wait, "wq": wq, "w": w, "lq": lam * wq, "l": lam * w}


def replicas_needed(lam, mu, max_wq=None, max_rho=None):
    if max_wq is None and max_rho is None:
        raise ValueError("give max_wq, max_rho or both")
    if max_wq is not None and max_wq <= 0:
        raise ValueError("max_wq must be positive")
    if max_rho is not None and not 0 < max_rho <= 1:
        raise ValueError("max_rho must be in (0, 1]")
    if lam <= 0 or mu <= 0:
        raise ValueError("arrival rate and service rate must be positive")
    c = math.floor(lam / mu) + 1                             # the smallest stable pool (rho < 1)
    while True:
        r = mmc_wait(lam, mu, c)
        if (max_rho is None or r["rho"] <= max_rho) and (max_wq is None or r["wq"] <= max_wq):
            return c
        c += 1


def simulate_batching(arrivals, max_batch, timeout, overhead, per_item):
    t = np.asarray(arrivals, dtype=float).ravel()
    n = len(t)
    if n == 0:
        raise ValueError("no arrivals")
    if np.any(np.diff(t) < 0):
        raise ValueError("arrivals must be sorted")
    if max_batch < 1 or timeout < 0 or overhead < 0 or per_item < 0 or overhead + per_item <= 0:
        raise ValueError("need max_batch >= 1, timeout >= 0, overhead >= 0, per_item >= 0, overhead + per_item > 0")
    lat = np.empty(n)
    sizes = []
    free = -math.inf                                         # time the worker becomes free
    busy = 0.0
    i = 0                                                    # oldest request not yet sent
    while i < n:
        full = t[i + max_batch - 1] if i + max_batch - 1 < n else math.inf
        t_d = max(free, min(full, t[i] + timeout))
        j = min(i + max_batch, int(np.searchsorted(t, t_d, side="right")))
        b = j - i
        service = overhead + per_item * b
        done = t_d + service
        lat[i:j] = done - t[i:j]
        sizes.append(b)
        busy += service
        free = done
        i = j
    span = free - t[0]
    return {"latencies": lat, "batch_sizes": sizes, "throughput": n / span, "utilisation": busy / span}
