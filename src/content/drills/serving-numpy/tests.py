# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
from fractions import Fraction as _Fr

import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _ref_nearest_rank(x, p):
    # exact integer arithmetic for integer p: rank = ceil(p * n / 100), at least 1
    s = sorted(float(v) for v in x)
    n = len(s)
    rank = max(1, -(-p * n // 100))
    return s[rank - 1]


def _ref_erlang_c(lam, mu, c):
    # independent reference: terms a^k / k! in log space (lgamma), log-sum-exp, then the textbook formula
    a = lam / mu
    rho = a / c
    logs = [k * _math.log(a) - _math.lgamma(k + 1) for k in range(c)]
    log_top = c * _math.log(a) - _math.lgamma(c + 1) - _math.log(1 - rho)
    m = max(logs + [log_top])
    s = sum(_math.exp(v - m) for v in logs)
    top = _math.exp(log_top - m)
    return top / (s + top)


def _ref_wq(lam, mu, c):
    return _ref_erlang_c(lam, mu, c) / (c * mu - lam)


def _ref_batcher(t, B, timeout, overhead, per_item):
    # independent reference: scan the candidate moments in time order and send a batch at the first moment
    # when the worker is free AND (the queue holds B requests OR the oldest one has waited `timeout`)
    t = [float(v) for v in t]
    n = len(t)
    lat = [0.0] * n
    sizes = []
    free = -_math.inf
    i = 0
    while i < n:
        cands = sorted(set([free, t[i] + timeout] + t[i:]))
        for now in cands:
            if now < t[i]:
                continue
            waiting = sum(1 for j in range(i, n) if t[j] <= now)
            if now >= free and (waiting >= B or now >= t[i] + timeout):
                break
        b = min(B, waiting)
        done = now + (overhead + per_item * b)
        for j in range(i, i + b):
            lat[j] = done - t[j]
        sizes.append(b)
        free = done
        i += b
    return lat, sizes


# ---------- latency_percentiles ----------

def test_pct_hand():
    "latency_percentiles: nearest-rank by hand ([15, 20, 35, 40, 50]: p5 → 15, p30 → 20, p40 → 20, p50 → 35, p100 → 50; p0 → min)"
    x = [35, 50, 15, 40, 20]
    got = latency_percentiles(x, ps=(0, 5, 30, 40, 50, 100))
    want = {0: 15.0, 5: 15.0, 30: 20.0, 40: 20.0, 50: 35.0, 100: 50.0}
    assert isinstance(got, dict), f"return a dict {{p: value}}, got {type(got).__name__}"
    assert set(got) == set(want), f"keys {sorted(got)}, expected {sorted(want)} (the p values you were given)"
    for p, v in want.items():
        assert got[p] == v, f"p{p}: got {got[p]}, expected {v} (rank ceil({p}/100 · 5) = {max(1, -(-p * 5 // 100))} of the sorted samples)"
    d = latency_percentiles(list(range(1, 101)))
    assert set(d) == {50, 95, 99}, f"default ps should give keys 50, 95, 99, got {sorted(d)}"
    assert (d[50], d[95], d[99]) == (50, 95, 99), f"1..100: got p50, p95, p99 = {d[50]}, {d[95]}, {d[99]}, expected 50, 95, 99"
    d = latency_percentiles(list(range(1, 101)), ps=(7, 29, 57))
    assert (d[7], d[29], d[57]) == (7, 29, 57), f"1..100, p7, p29, p57: got {d[7]}, {d[29]}, {d[57]}, expected 7, 29, 57 (compute p · n / 100, not p / 100 · n: 0.07 · 100 = 7.000000000000001 in floating point)"


def test_pct_not_interpolated():
    "latency_percentiles: returns real samples, not numpy's default linear interpolation (1..10: p50 = 5, not 5.5; p95 = 10, not 9.55)"
    x = _np.arange(1, 11)
    d = latency_percentiles(x, ps=(50, 95))
    lin = _np.percentile(x, [50, 95])
    assert (d[50], d[95]) == (5.0, 10.0), f"got p50 = {d[50]}, p95 = {d[95]}; expected 5 and 10 (nearest rank). np.percentile's default gives {lin[0]}, {lin[1]}"
    rng = _np.random.default_rng(0)
    for n in (1, 2, 7, 100, 1001):
        s = rng.lognormal(3.0, 0.8, n)
        ps = (0, 1, 10, 25, 50, 75, 90, 95, 99, 100)
        d = latency_percentiles(s, ps=ps)
        for p in ps:
            want = _ref_nearest_rank(s, p)
            assert d[p] == want, f"n={n}, p{p}: got {d[p]}, expected {want} (the sample at rank ceil(p · n / 100))"
            assert d[p] in set(s.tolist()), f"n={n}, p{p}: {d[p]} is not one of the samples"


def test_pct_monotone_errors():
    "latency_percentiles: monotone in p, p100 = max; ValueError for empty input and p outside [0, 100]"
    rng = _np.random.default_rng(1)
    s = rng.pareto(2.0, 500) + 1.0
    ps = tuple(range(0, 101))
    d = latency_percentiles(s, ps=ps)
    vals = [d[p] for p in ps]
    assert all(a <= b for a, b in zip(vals, vals[1:])), "percentiles must not decrease as p grows"
    assert vals[0] == s.min() and vals[-1] == s.max(), "p0 must be the minimum and p100 the maximum"
    for bad in (([], (50,)), ([1.0, 2.0], (-1,)), ([1.0, 2.0], (101,)), ([1.0], (50, 100.5))):
        try:
            latency_percentiles(bad[0], ps=bad[1])
        except ValueError:
            continue
        raise AssertionError(f"samples={bad[0]}, ps={bad[1]}: expected ValueError")


# ---------- fanout_slow_prob / max_fanout ----------

def test_fanout_prob():
    "fanout_slow_prob: 1 − 0.99^100 ≈ 0.634 (The Tail at Scale); n = 1 gives p_slow; p_slow = 0 and 1; grows with n"
    v = fanout_slow_prob(0.01, 100)
    assert abs(v - 0.6339676587267709) < 1e-12, f"p_slow = 0.01, n = 100: got {v}, expected 1 − 0.99^100 ≈ 0.634"
    assert abs(fanout_slow_prob(0.01, 1) - 0.01) < 1e-15, "n = 1: the request is slow exactly when its one backend is slow"
    assert fanout_slow_prob(0.3, 0) == 0, "n = 0: no backend, nothing can be slow"
    assert fanout_slow_prob(0.0, 1000) == 0, "p_slow = 0: never slow"
    assert fanout_slow_prob(1.0, 5) == 1, "p_slow = 1: always slow"
    assert abs(fanout_slow_prob(0.001, 2000) - (1 - 0.999 ** 2000)) < 1e-12, "p_slow = 0.001, n = 2000: expected 1 − 0.999^2000 ≈ 0.865"
    vals = [fanout_slow_prob(0.02, n) for n in range(0, 300, 10)]
    assert all(a < b for a, b in zip(vals, vals[1:])), "the probability must grow with n"


def test_max_fanout_hand():
    "max_fanout: p_slow = 0.01 → 68 backends for target 0.5, 10 for target 0.1; p_slow = 0.001, target 0.05 → 51"
    for p, t, want in ((0.01, 0.5, 68), (0.01, 0.1, 10), (0.001, 0.05, 51), (0.01, 0.25, 28)):
        got = max_fanout(p, t)
        assert got == want, f"p_slow = {p}, target = {t}: got {got}, expected {want} (1 − (1 − p)^n ≤ target ⇔ n ≤ ln(1 − target) / ln(1 − p))"
        assert fanout_slow_prob(p, got) <= t < fanout_slow_prob(p, got + 1), f"p_slow = {p}, target = {t}: {got} is not the largest n with fanout_slow_prob ≤ target"


def test_max_fanout_boundary_edges():
    "max_fanout: target exactly equal to fanout_slow_prob(p, n) gives n; p_slow = 0 → inf; p_slow = 1 → 0; one backend already too slow → 0"
    for p in (0.01, 0.001, 0.05, 0.003):
        for n in (1, 3, 6, 8, 11, 17, 40, 99, 250):
            t = fanout_slow_prob(p, n)
            got = max_fanout(p, t)
            assert got == n, f"p_slow = {p}, target = fanout_slow_prob({p}, {n}) = {t!r}: got {got}, expected {n} (the closed form can be off by one in floating point: check the boundary with fanout_slow_prob)"
    assert max_fanout(0.0, 0.01) == _math.inf, "p_slow = 0: any fan-out is fine, expected math.inf"
    assert max_fanout(1.0, 0.5) == 0, "p_slow = 1: every backend is slow, expected 0"
    assert max_fanout(0.2, 0.1) == 0, "p_slow = 0.2, target = 0.1: even one backend breaks the target, expected 0"


# ---------- mmc_wait ----------

def test_mm1():
    "mmc_wait: c = 1 is M/M/1 (p_wait = ρ, w = 1/(μ − λ)); at ρ = 0.5, 0.9, 0.99 the time in system is 2/μ, 10/μ, 100/μ"
    r = mmc_wait(9.0, 10.0, 1)
    for k in ("rho", "p_wait", "wq", "w", "lq", "l"):
        assert k in r, f"missing key {k!r}"
    assert _close(r["rho"], 0.9) and _close(r["p_wait"], 0.9), f"M/M/1, λ = 9, μ = 10: rho and p_wait should both be 0.9, got {r['rho']}, {r['p_wait']}"
    assert _close(r["w"], 1.0), f"M/M/1, λ = 9, μ = 10: w = 1/(10 − 9) = 1.0 = 10/μ, got {r['w']}"
    assert _close(r["wq"], 0.9), f"M/M/1: wq = ρ/(μ − λ) = 0.9, got {r['wq']}"
    for rho, mult in ((0.5, 2), (0.9, 10), (0.99, 100)):
        w = mmc_wait(rho * 20.0, 20.0, 1)["w"]
        assert _close(w * 20.0, mult), f"M/M/1 at ρ = {rho}: w · μ = {w * 20.0:.4f}, expected 1/(1 − ρ) = {mult}"


def test_mmc_textbook():
    "mmc_wait: λ = 2, μ = 1, c = 3 → p_wait = 4/9, wq = 4/9, w = 13/9; λ = 10, μ = 4, c = 3 → p_wait = 125/178 ≈ 0.702, wq = 125/356 ≈ 0.351"
    cases = (
        (2.0, 1.0, 3, _Fr(4, 9), _Fr(4, 9)),            # a = 2: sum 1 + 2 + 2 = 5, top (8/6)·3 = 4, C = 4/9
        (10.0, 4.0, 3, _Fr(125, 178), _Fr(125, 356)),   # a = 2.5: sum 1 + 2.5 + 3.125 = 6.625, top (15.625/6)·6 = 15.625
    )
    for lam, mu, c, pw, wq in cases:
        r = mmc_wait(lam, mu, c)
        assert _close(r["rho"], lam / (c * mu)), f"λ={lam}, μ={mu}, c={c}: rho = λ/(cμ) = {lam / (c * mu):.4f}, got {r['rho']}"
        assert _close(r["p_wait"], pw), f"λ={lam}, μ={mu}, c={c}: p_wait (Erlang C) = {float(pw):.6f}, got {r['p_wait']:.6f} (Erlang B would give a smaller number)"
        assert _close(r["wq"], wq), f"λ={lam}, μ={mu}, c={c}: wq = p_wait/(cμ − λ) = {float(wq):.6f}, got {r['wq']:.6f}"
        assert _close(r["w"], wq + _Fr(1) / _Fr(mu)), f"λ={lam}, μ={mu}, c={c}: w = wq + 1/μ = {float(wq + _Fr(1) / _Fr(mu)):.6f}, got {r['w']:.6f}"


def test_mmc_little():
    "mmc_wait: Little's law (lq = λ·wq, l = λ·w), l − lq = λ/μ busy servers, 0 < p_wait < 1, matches a reference"
    rng = _np.random.default_rng(2)
    for _ in range(40):
        c = int(rng.integers(1, 40))
        mu = float(rng.uniform(0.5, 50))
        lam = float(rng.uniform(0.05, 0.98)) * c * mu
        r = mmc_wait(lam, mu, c)
        assert _close(r["lq"], lam * r["wq"]) and _close(r["l"], lam * r["w"]), f"λ={lam:.3f}, μ={mu:.3f}, c={c}: Little's law broken (lq = λ·wq, l = λ·w)"
        assert _close(r["l"] - r["lq"], lam / mu, 1e-7), f"λ={lam:.3f}, μ={mu:.3f}, c={c}: l − lq should be λ/μ (mean number in service)"
        assert 0 < r["p_wait"] < 1, f"p_wait must be a probability strictly between 0 and 1, got {r['p_wait']}"
        assert _close(r["p_wait"], _ref_erlang_c(lam, mu, c), 1e-9), f"λ={lam:.3f}, μ={mu:.3f}, c={c}: p_wait {r['p_wait']:.8f}, reference {_ref_erlang_c(lam, mu, c):.8f}"


def test_mmc_pooling():
    "mmc_wait: one pooled M/M/2 beats two separate M/M/1 at half the load (w ≈ 5.26 vs 10 at ρ = 0.9); bigger pools wait less at the same ρ"
    pooled = mmc_wait(1.8, 1.0, 2)
    single = mmc_wait(0.9, 1.0, 1)
    assert _close(pooled["w"], 100 / 19), f"M/M/2, λ = 1.8, μ = 1: w = 81/19 + 1 = 100/19 ≈ 5.263, got {pooled['w']:.4f}"
    assert _close(single["w"], 10.0), f"M/M/1, λ = 0.9, μ = 1: w = 10, got {single['w']:.4f}"
    assert pooled["w"] < single["w"], "pooling must lower the mean time in system"
    wqs = [mmc_wait(0.9 * c, 1.0, c)["wq"] for c in (1, 2, 4, 8, 16, 64)]
    assert all(a > b for a, b in zip(wqs, wqs[1:])), f"at ρ = 0.9, wq for c = 1, 2, 4, 8, 16, 64 should fall: {[round(v, 4) for v in wqs]}"


def test_mmc_large():
    "mmc_wait: large pools (c = 500 and 2,000) give finite, correct values: no overflow from a^c and c!"
    for lam, mu, c in ((480.0, 1.0, 500), (1900.0, 1.0, 2000), (38000.0, 20.0, 2000)):
        r = mmc_wait(lam, mu, c)
        assert all(_math.isfinite(float(r[k])) for k in ("p_wait", "wq", "w")), f"c = {c}: got non-finite values {r} (compute the terms iteratively and keep them small)"
        want = _ref_erlang_c(lam, mu, c)
        assert _close(r["p_wait"], want, 1e-8), f"λ={lam}, μ={mu}, c={c}: p_wait {r['p_wait']}, expected {want:.10f}"


def test_mmc_errors():
    "mmc_wait: ValueError when ρ ≥ 1 (λ = cμ and above) or λ, μ, c are not positive"
    for args in ((20.0, 10.0, 2), (25.0, 10.0, 2), (1.0, 1.0, 1), (0.0, 1.0, 1), (-1.0, 1.0, 1), (1.0, 0.0, 2), (1.0, 2.0, 0)):
        try:
            mmc_wait(*args)
        except ValueError:
            continue
        raise AssertionError(f"mmc_wait{args}: expected ValueError")


# ---------- replicas_needed ----------

def test_replicas_hand():
    "replicas_needed: 400 req/s, μ = 20 → 21 for stability, 29 for ρ ≤ 0.7, 25 for ρ ≤ 0.8 (equal counts), 24 for wq ≤ 5 ms, 26 for wq ≤ 2 ms"
    cases = (
        (dict(max_rho=1.0), 21, "ρ < 1 is always required: 400/20 = 20 replicas would be exactly saturated"),
        (dict(max_rho=0.7), 29, "400 / (20 · 0.7) = 28.57 → 29"),
        (dict(max_rho=0.8), 25, "400 / (25 · 20) = 0.8 exactly, and ρ ≤ max_rho allows equality"),
        (dict(max_wq=0.005), 24, "wq is 6.93 ms at c = 23 and 3.73 ms at c = 24"),
        (dict(max_wq=0.002), 26, "wq is 2.09 ms at c = 25 and 1.19 ms at c = 26"),
        (dict(max_wq=0.005, max_rho=0.7), 29, "both constraints: the stricter one wins"),
        (dict(max_wq=0.0005, max_rho=0.8), 28, "wq is 0.69 ms at c = 27 and 0.39 ms at c = 28"),
    )
    for kw, want, why in cases:
        got = replicas_needed(400.0, 20.0, **kw)
        assert got == want, f"replicas_needed(400, 20, {kw}): got {got}, expected {want} ({why})"


def test_replicas_minimal():
    "replicas_needed: the answer meets every constraint and one replica fewer does not (random cases)"
    rng = _np.random.default_rng(3)
    for _ in range(30):
        mu = float(rng.uniform(1, 30))
        lam = float(rng.uniform(1, 60)) * mu
        max_wq = float(rng.choice([0.0, 0.2, 0.05, 0.01])) / mu or None
        max_rho = float(rng.choice([0.0, 0.6, 0.75, 0.9])) or None
        if max_wq is None and max_rho is None:
            max_rho = 0.8
        c = replicas_needed(lam, mu, max_wq=max_wq, max_rho=max_rho)

        def ok(k):
            if lam / (k * mu) >= 1:
                return False
            return (max_rho is None or lam / (k * mu) <= max_rho) and (max_wq is None or _ref_wq(lam, mu, k) <= max_wq)

        assert ok(c), f"λ={lam:.2f}, μ={mu:.2f}, max_wq={max_wq}, max_rho={max_rho}: c = {c} breaks a constraint"
        assert not ok(c - 1), f"λ={lam:.2f}, μ={mu:.2f}, max_wq={max_wq}, max_rho={max_rho}: c − 1 = {c - 1} already works, so {c} is not the smallest"


def test_replicas_errors():
    "replicas_needed: ValueError when neither max_wq nor max_rho is given"
    try:
        replicas_needed(400.0, 20.0)
    except ValueError:
        return
    raise AssertionError("replicas_needed(400, 20) with no constraint: expected ValueError")


# ---------- simulate_batching ----------

def test_batch_size_one():
    "simulate_batching: max_batch = 1 is no batching (latency = waiting + overhead + per_item; timeout plays no role)"
    t = [0.0, 0.5, 3.0, 3.2]
    r = simulate_batching(t, 1, 10.0, 0.4, 0.6)
    lat = _np.asarray(r["latencies"], dtype=float)
    want = [1.0, 1.5, 1.0, 1.8]                         # services 0–1, 1–2, 3–4, 4–5
    assert isinstance(r["latencies"], _np.ndarray), "latencies must be a numpy array"
    assert lat.shape == (4,) and _np.allclose(lat, want, atol=1e-9), f"latencies {lat.tolist()}, expected {want} (each request is served alone, as soon as the worker is free)"
    assert list(r["batch_sizes"]) == [1, 1, 1, 1], f"batch sizes {list(r['batch_sizes'])}, expected [1, 1, 1, 1]"
    assert _close(r["throughput"], 0.8) and _close(r["utilisation"], 0.8), f"4 requests in 5 s, 4 s busy: throughput 0.8 and utilisation 0.8, got {r['throughput']}, {r['utilisation']}"


def test_batch_burst():
    "simulate_batching: 8 requests at t = 0, max_batch 4 → two batches of 4; the second waits for the busy worker (latencies 6 and 12)"
    r = simulate_batching(_np.zeros(8), 4, 1.0, 2.0, 1.0)
    lat = _np.asarray(r["latencies"], dtype=float)
    assert list(r["batch_sizes"]) == [4, 4], f"batch sizes {list(r['batch_sizes'])}, expected [4, 4]"
    want = [6.0] * 4 + [12.0] * 4
    assert _np.allclose(lat, want, atol=1e-9), f"latencies {lat.tolist()}, expected {want} (batch 1 runs 0–6; batch 2 can only start when the worker is free at 6)"
    assert _close(r["throughput"], 8 / 12) and _close(r["utilisation"], 1.0), f"throughput should be 8/12, utilisation 1.0; got {r['throughput']}, {r['utilisation']}"


def test_batch_sparse_timeout():
    "simulate_batching: sparse traffic → every request waits exactly `timeout`, then runs alone (latency = timeout + overhead + per_item)"
    t = [0.0, 10.0, 20.0]
    r = simulate_batching(t, 4, 0.5, 1.0, 0.25)
    lat = _np.asarray(r["latencies"], dtype=float)
    assert list(r["batch_sizes"]) == [1, 1, 1], f"batch sizes {list(r['batch_sizes'])}, expected [1, 1, 1]"
    assert _np.allclose(lat, 1.75, atol=1e-9), f"latencies {lat.tolist()}, expected 1.75 each (0.5 waiting for more requests + 1 + 0.25)"
    assert _close(r["throughput"], 3 / 21.75) and _close(r["utilisation"], 3.75 / 21.75), "span is 0 → 21.75: throughput 3/21.75, utilisation 3.75/21.75"
    lat0 = _np.asarray(simulate_batching(t, 4, 0.0, 1.0, 0.25)["latencies"], dtype=float)
    assert _np.allclose(lat0, 1.25, atol=1e-9), f"timeout = 0: latencies {lat0.tolist()}, expected 1.25 each (no waiting)"


def test_batch_cutoff():
    "simulate_batching: the timeout cuts a partial batch; a full batch goes at once; a request arriving exactly at dispatch time joins"
    r = simulate_batching([0.0, 0.3, 0.6, 0.9, 1.2], 4, 0.7, 1.0, 0.1)
    lat = _np.asarray(r["latencies"], dtype=float)
    assert list(r["batch_sizes"]) == [3, 2], f"batch sizes {list(r['batch_sizes'])}, expected [3, 2] (timeout at 0.7 takes 0, 0.3, 0.6; the rest goes at 2.0 when the worker is free)"
    want = [2.0, 1.7, 1.4, 2.3, 2.0]
    assert _np.allclose(lat, want, atol=1e-9), f"latencies {lat.tolist()}, expected {want} (batch 1: 0.7–2.0, batch 2: 2.0–3.2)"
    r = simulate_batching([0.0, 0.1, 0.2, 0.3, 5.0], 4, 1.0, 1.0, 0.25)
    lat = _np.asarray(r["latencies"], dtype=float)
    assert list(r["batch_sizes"]) == [4, 1], f"batch sizes {list(r['batch_sizes'])}, expected [4, 1]"
    want = [2.3, 2.2, 2.1, 2.0, 2.25]
    assert _np.allclose(lat, want, atol=1e-9), f"latencies {lat.tolist()}, expected {want} (the queue is full at 0.3, so batch 1 goes at 0.3, not at the timeout 1.0)"
    r = simulate_batching([0.0, 1.0, 1.5], 3, 1.0, 1.0, 0.0)
    assert list(r["batch_sizes"]) == [2, 1], f"batch sizes {list(r['batch_sizes'])}, expected [2, 1] (the request at 1.0 arrives exactly at dispatch time 0 + 1.0 and joins: arrival ≤ t_d)"


def test_batch_throughput():
    "simulate_batching: under heavy load (500 req/s, 6 ms per single request) max_batch 8 serves far more than max_batch 1"
    rng = _np.random.default_rng(4)
    t = _np.cumsum(rng.exponential(1 / 500, 2000))
    r1 = simulate_batching(t, 1, 0.002, 0.005, 0.001)
    r8 = simulate_batching(t, 8, 0.002, 0.005, 0.001)
    assert r1["throughput"] <= 1 / 0.006 + 1e-6, f"max_batch 1 cannot beat 1 / 6 ms ≈ 166.7 req/s, got {r1['throughput']:.1f}"
    assert r8["throughput"] > 2 * r1["throughput"], f"max_batch 8: {r8['throughput']:.1f} req/s vs max_batch 1: {r1['throughput']:.1f}; batching should more than double throughput"
    m1, m8 = float(_np.mean(r1["latencies"])), float(_np.mean(r8["latencies"]))
    assert m8 < m1 / 10, f"mean latency with batching {m8 * 1000:.1f} ms should be far below {m1 * 1000:.1f} ms (without batching the queue grows without limit)"
    assert r1["utilisation"] > 0.99, f"max_batch 1 is overloaded: the worker should be busy almost all the time, got {r1['utilisation']:.3f}"


def test_batch_reference():
    "simulate_batching matches a reference simulator on random traffic; latencies ≥ overhead + per_item; batch sizes add up"
    rng = _np.random.default_rng(5)
    for trial in range(30):
        n = int(rng.integers(1, 120))
        # times are multiples of 1/32 s, so every sum is exact in floating point and exact ties (arrival = t_d) happen often
        t = _np.sort(_np.round(rng.uniform(0, rng.uniform(0.5, 20), n) * 32) / 32)
        B = int(rng.integers(1, 9))
        timeout = float(rng.choice([0.0, 1 / 16, 1 / 4, 1.0]))
        overhead, per_item = float(rng.choice([0.0, 1 / 8, 1 / 4])), float(rng.choice([1 / 32, 1 / 16, 1 / 8]))
        r = simulate_batching(t, B, timeout, overhead, per_item)
        lat = _np.asarray(r["latencies"], dtype=float)
        want_lat, want_sizes = _ref_batcher(t, B, timeout, overhead, per_item)
        assert list(r["batch_sizes"]) == want_sizes, f"trial {trial} (n={n}, max_batch={B}, timeout={timeout}): batch sizes differ from the reference, first ones {list(r['batch_sizes'])[:6]} vs {want_sizes[:6]}"
        assert _np.allclose(lat, want_lat, atol=1e-9), f"trial {trial}: latencies differ from the reference"
        assert sum(r["batch_sizes"]) == n and max(r["batch_sizes"]) <= B, "every request is in exactly one batch of at most max_batch"
        assert (lat >= overhead + per_item - 1e-9).all(), "a latency is shorter than overhead + per_item"
        span = float(_np.max(t + lat)) - float(t[0])
        assert _close(r["throughput"], n / span), f"trial {trial}: throughput should be n / (last completion − first arrival)"
        busy = sum(overhead + per_item * b for b in want_sizes)
        assert _close(r["utilisation"], busy / span), f"trial {trial}: utilisation should be busy time / span"
        assert 0 < r["utilisation"] <= 1 + 1e-9, "utilisation must be in (0, 1]"


def test_no_mutation():
    "no function changes its inputs; lists and numpy arrays both work"
    s = _np.array([5.0, 1.0, 3.0, 2.0])
    s_list = [5.0, 1.0, 3.0, 2.0]
    t = _np.array([0.0, 0.2, 0.2, 1.0])
    keep_s, keep_t = s.copy(), t.copy()
    latency_percentiles(s); latency_percentiles(s_list)
    simulate_batching(t, 2, 0.1, 0.1, 0.1); simulate_batching([0.0, 0.2, 0.2, 1.0], 2, 0.1, 0.1, 0.1)
    assert (s == keep_s).all(), "samples was modified (sort a copy, not in place)"
    assert s_list == [5.0, 1.0, 3.0, 2.0], "the samples list was modified"
    assert (t == keep_t).all(), "arrivals was modified"


_results = []
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        try:
            _fn()
            _results.append({"id": _name, "name": _fn.__doc__, "ok": True})
        except NotImplementedError:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": "not implemented yet", "code": "not_implemented"})
        except Exception as _e:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": f"{type(_e).__name__}: {str(_e)[:300]}"})
_json.dumps(_results)
