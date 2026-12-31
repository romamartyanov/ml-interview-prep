import math

import numpy as np

# numpy + the Python standard library only (math). Inputs may be Python lists or numpy arrays. Do not modify them.
# Time units are yours to pick (seconds, milliseconds), but use the same unit everywhere: rates are "per that unit".


def latency_percentiles(samples, ps=(50, 95, 99)):
    """Nearest-rank percentiles. Return a dict {p: value} with one entry per p in ps (value as a float).

    - sort a copy of the samples; for each p the answer is the sample at rank ceil(p * n / 100), counting from 1;
      p = 0 gives the minimum (rank 1)
    - compute p * n / 100 (multiply first): p / 100 * n can land just above an integer in floating point
    - ValueError if samples is empty or any p is outside [0, 100]
    """
    raise NotImplementedError


def fanout_slow_prob(p_slow, n):
    """Chance that a request which waits for n backends is slow, if each backend is slow with probability p_slow
    (independently): 1 - (1 - p_slow) ** n."""
    raise NotImplementedError


def max_fanout(p_slow, target):
    """The largest n >= 0 with fanout_slow_prob(p_slow, n) <= target.

    - p_slow = 0 (or target = 1): every n works -> return math.inf
    - if even n = 1 breaks the target, return 0
    - the closed form n <= ln(1 - target) / ln(1 - p_slow) can be off by one in floating point:
      confirm the answer with fanout_slow_prob itself
    """
    raise NotImplementedError


def mmc_wait(lam, mu, c):
    """M/M/c queue: Poisson arrivals at rate lam, c servers, each serving at rate mu (exponential service times).

    Return a dict with keys:
      rho    = lam / (c * mu)                 utilisation of each server
      p_wait = Erlang C                       chance that a request has to wait in the queue
      wq     = p_wait / (c * mu - lam)        mean wait in the queue
      w      = wq + 1 / mu                    mean time in the system
      lq, l  = lam * wq, lam * w              mean number waiting / in the system (Little's law)
    ValueError if rho >= 1, lam <= 0, mu <= 0, or c is not a positive integer.
    Build the terms a**k / k! one from the previous one (or use the Erlang B recursion), never a**c and c!
    directly: for c in the thousands they overflow.
    """
    raise NotImplementedError


def replicas_needed(lam, mu, max_wq=None, max_rho=None):
    """The smallest number of replicas c that meets every constraint that is given:
    mmc_wait(...)["wq"] <= max_wq and rho <= max_rho. rho < 1 is always required.
    ValueError if neither max_wq nor max_rho is given."""
    raise NotImplementedError


def simulate_batching(arrivals, max_batch, timeout, overhead, per_item):
    """One worker with a dynamic batcher. arrivals: sorted 1-D arrival times. Rules, exactly:

    - the oldest waiting request is i. Let full = arrival time of request i + max_batch - 1 (when the queue reaches
      max_batch; infinity if there are not that many requests left) and deadline = arrivals[i] + timeout.
      The batch is sent at t_d = max(worker_free_time, min(full, deadline)). The worker starts free.
    - the batch takes every waiting request with arrival <= t_d, oldest first, at most max_batch of them
    - the batch runs from t_d to t_d + overhead + per_item * b (b = batch size); the worker is busy until then.
      Each request's latency = completion time - its own arrival time.

    Return a dict:
      latencies    numpy float array, in arrival order
      batch_sizes  list of ints, in the order the batches run
      throughput   number of requests / (last completion - first arrival)
      utilisation  total busy time / (last completion - first arrival)
    ValueError if arrivals is empty or not sorted, max_batch < 1, timeout, overhead or per_item < 0,
    or overhead + per_item == 0.
    """
    raise NotImplementedError
